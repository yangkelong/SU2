/*!
 * \file su2_amgx.cuh
 * \brief Distributed double-precision AmgX backend for flow and turbulence blocks.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

// Keep SU2's original edge Jacobians. AmgX expects one dense block per
// directed entry, including constrained wall/periodic rows.
template <int K, int D>
__global__ void packAmgx(unsigned rows, View<D> v, double* values) {
  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= rows) return;
  constexpr int B = K * K;
  double* diag = values + (i + v.row[i]) * B;
  for (int k = 0; k < B; ++k) diag[k] = v.diagonal[i * B + k];
  for (unsigned a = v.row[i]; a < v.row[i+1]; ++a)
    iluBlock<K>(v, i, a, values + (i + a + 1) * B);
}

// Verify the downloaded increment using SU2's own distributed matrix product.
// The library's estimated Krylov residual need not be the true residual.
static __global__ void amgxNorm(size_t n, const double* rhs, const double* ax, double* sums) {
  double sum = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const double x = blockIdx.y ? rhs[i] - ax[i] : rhs[i];
    sum += x * x;
  }
  fgmres::reduce(sum, sums + blockIdx.y);
}

// Avoid AmgX's absolute 1e-20 stopping floor on a small correction
// (especially SA). All ranks use the same exact power-of-two scaling.
static __global__ void scaleAmgx(size_t n, const double* in, const double* norm2, double* out, bool restore) {
  int exponent = 0;
  if (*norm2 > 0 && isfinite(*norm2)) frexp(sqrt(*norm2), &exponent);
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    out[i] = ldexp(in[i], restore ? exponent : -exponent);
}

static __global__ void amgxReport(const double* sums, int iterations, KrylovData* k) {
  k->iterations = iterations;
  k->relative = sums[0] > 0 ? sqrt(sums[1] / sums[0]) : sqrt(sums[1]);
  k->failed = !isfinite(sums[0]) || !isfinite(sums[1]) || !isfinite(k->relative);
  k->done = true;
}

class AmgxMatrix;

class AmgxResources {
  friend class AmgxMatrix;
  MPI_Comm comm;
  AMGX_config_handle config{};
  AMGX_resources_handle resources{};
  std::vector<int> row, column, offsets;
  int n, nnz, pendingUploads;
  bool refine;

 public:
  AmgxResources(const Options& o, const Mesh& mesh) {
    MPI_Comm_dup(MPI_Comm_f2c(o.mpiComm), &comm);
    if (mesh.offsets.back() > INT_MAX || size_t(o.points) + mesh.row[o.points] > INT_MAX)
      fail("32-bit block CSR index overflow.");
    offsets.assign(mesh.offsets.begin(), mesh.offsets.end());
    pendingUploads = o.amgxTurb ? 2 : 1;
    n = o.points;
    nnz = n + mesh.row[n];
    row.reserve(n + 1);
    column.reserve(nnz);
    for (int i = 0; i < n; ++i) {
      row.push_back(column.size());
      column.push_back(mesh.globalRows[i]);
      for (unsigned a = mesh.row[i]; a < mesh.row[i+1]; ++a) {
        int id = mesh.incident[a];
        const auto& e = mesh.edges[std::abs(id)-1];
        column.push_back(mesh.globalRows[id > 0 ? e.right : e.left]);
      }
    }
    row.push_back(nnz);
    int device;
    gpuErrChk(cudaGetDevice(&device));
    check(AMGX_initialize());
    // AmgX RELATIVE_INI also stops at 1e-12 in double precision.
    // For tighter requests reserve half the budget for a restart with a
    // freshly computed residual and reuse the existing matrix and hierarchy.
    refine = o.tolerance < 1.e-12 && o.steps >= 2;
    const unsigned budget = refine ? o.steps / 2 : o.steps;
    std::ostringstream cfg;
    cfg.precision(17);
    cfg << "config_version=2, ";
    if (o.compactAmgx) cfg << "device_alloc_scaling_factor=0, ";
    cfg << "solver(main)=FGMRES, main:norm=L2, main:use_scalar_norm=1,"
           "main:monitor_residual=1, main:convergence=RELATIVE_INI, main:max_iters=" << budget
        << ", main:gmres_n_restart=" << std::min<unsigned>(o.window, budget) << ", main:tolerance=" << o.tolerance;
    if (o.amgx == 2)
      cfg << ", main:preconditioner(pc)=AMG, pc:algorithm=AGGREGATION, pc:selector="
          << "SIZE_" << static_cast<unsigned>(o.amgxAggregateSize)
          << ",pc:smoother=BLOCK_JACOBI, pc:presweeps=1, pc:postsweeps=1, pc:max_iters=1,"
             "pc:cycle=V, pc:coarse_solver=NOSOLVER, pc:min_coarse_rows=32, pc:max_levels=10";
    else
      cfg << ", main:preconditioner(pc)=BLOCK_JACOBI, pc:max_iters=1, pc:relaxation_factor=1";
    const char* requested = std::getenv("SU2_CUDA_AMGX_COMM");
    const char* transport = std::getenv("SU2_CUDA_COMM");
    if (requested && std::string(requested) != "MPI" && std::string(requested) != "MPI_DIRECT")
      fail("SU2_CUDA_AMGX_COMM must be MPI or MPI_DIRECT.");
    const int direct = requested ? std::string(requested) == "MPI_DIRECT"
                                 : transport && std::string(transport) == "MPI_DIRECT";
    int rootMode = direct;
    MPI_Bcast(&rootMode, 1, MPI_INT, 0, comm);
    if (rootMode != direct) fail("Inconsistent SU2_CUDA_AMGX_COMM across ranks.");
    if (direct && !cudaAwareMpiAvailable()) fail("AmgX MPI_DIRECT requires CUDA-aware MPI.");
    cfg << ", communicator=" << (direct ? "MPI_DIRECT" : "MPI");
    if (!o.mpiRank && o.devices > 1)
      std::cout << "CUDA AmgX communicator " << (direct ? "MPI_DIRECT" : "MPI") << std::endl;
    check(AMGX_config_create(&config, cfg.str().c_str()));
    check(AMGX_resources_create(&resources, config, &comm, 1, &device));
  }

  ~AmgxResources() {
    check(AMGX_resources_destroy(resources));
    check(AMGX_config_destroy(config));
    check(AMGX_finalize());
    MPI_Comm_free(&comm);
  }

  void fail(const char* msg) const {
    std::cerr << "CUDA AmgX: " << msg << std::endl;
    MPI_Abort(comm, 1);
  }
  void check(AMGX_RC result) const {
    if (result == AMGX_RC_OK) return;
    char error[4096]{};
    AMGX_get_error_string(result, error, sizeof(error));
    fail(error);
  }
};

class AmgxMatrix {
  AmgxResources& shared;
  AMGX_matrix_handle matrix{};
  AMGX_solver_handle solver{};
  AMGX_vector_handle x{}, b{};
  double* values = nullptr;
  int width;
  bool first = true;

  void fail(const char* msg) const { shared.fail(msg); }
  void check(AMGX_RC result) const { shared.check(result); }

 public:
  AmgxMatrix(AmgxResources& resources, int blockWidth) : shared(resources), width(blockWidth) {
    gpuErrChk(cudaMalloc(&values, size_t(shared.nnz) * width * width * sizeof(double)));
    check(AMGX_matrix_create(&matrix, shared.resources, AMGX_mode_dDDI));
    check(AMGX_vector_create(&x, shared.resources, AMGX_mode_dDDI));
    check(AMGX_vector_create(&b, shared.resources, AMGX_mode_dDDI));
    check(AMGX_solver_create(&solver, shared.resources, AMGX_mode_dDDI, shared.config));
  }

  ~AmgxMatrix() {
    check(AMGX_solver_destroy(solver));
    check(AMGX_vector_destroy(b));
    check(AMGX_vector_destroy(x));
    check(AMGX_matrix_destroy(matrix));
    gpuErrChk(cudaFree(values));
  }

  bool refine() const { return shared.refine; }

  template <int K, int D>
  int solve(View<D> v, const double* rhs, cudaStream_t stream) {
    if (K != width) fail("inconsistent AmgX block size.");
    const int n = shared.n, nnz = shared.nnz;
    packAmgx<K><<<blocks(n), threads, 0, stream>>>(n, v, values);
    gpuErrChk(cudaMemsetAsync(v.increment, 0, size_t(n) * K * sizeof(double), stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    if (first) {
      if (shared.offsets.size() == 2) {
        check(AMGX_matrix_upload_all(matrix, n, nnz, K, K, shared.row.data(), shared.column.data(), values, nullptr));
      } else {
        AMGX_distribution_handle dist;
        check(AMGX_distribution_create(&dist, shared.config));
        check(AMGX_distribution_set_32bit_colindices(dist, 1));
        check(AMGX_distribution_set_partition_data(dist, AMGX_DIST_PARTITION_OFFSETS, shared.offsets.data()));
        check(AMGX_matrix_upload_distributed(matrix, shared.offsets.back(), n, nnz, K, K, shared.row.data(),
                                             shared.column.data(), values, nullptr, dist));
        check(AMGX_distribution_destroy(dist));
      }
      check(AMGX_vector_bind(x, matrix));
      check(AMGX_vector_bind(b, matrix));
      // Both block widths share a graph. Release the host copies only
      // once the last distributed matrix has consumed it.
      if (--shared.pendingUploads == 0) {
        std::vector<int>().swap(shared.row);
        std::vector<int>().swap(shared.column);
      }
      first = false;
    } else {
      check(AMGX_matrix_replace_coefficients(matrix, n, nnz, values, nullptr));
    }
    check(AMGX_solver_setup(solver, matrix));
    check(AMGX_vector_upload(b, n, K, rhs));
    // Upload through the bound distributed manager to allocate and
    // permute the ghost tail. AMGX_vector_set_zero only sizes owned rows.
    check(AMGX_vector_upload(x, n, K, v.increment));
    int iterations = 0;
    for (int pass = 0; pass < (shared.refine ? 2 : 1); ++pass) {
      if (pass == 0)
        check(AMGX_solver_solve_with_0_initial_guess(solver, b, x));
      else
        check(AMGX_solver_solve(solver, b, x));
      AMGX_SOLVE_STATUS status;
      check(AMGX_solver_get_status(solver, &status));
      if (status != AMGX_SOLVE_SUCCESS && status != AMGX_SOLVE_NOT_CONVERGED)
        fail("linear solve failed or diverged");
      int count;
      check(AMGX_solver_get_iterations_number(solver, &count));
      iterations += count;
      if (count == 0) break;
    }
    check(AMGX_vector_download(x, v.increment));
    gpuErrChk(cudaDeviceSynchronize());
    return iterations;
  }
};
