/*!
 * \file su2_amgx.cuh
 * \brief Distributed double-precision AmgX backend for the implicit flow block.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

// Keep SU2's original edge Jacobians. AmgX expects one dense block per
// directed entry, including constrained wall/periodic rows.
template <int D>
__global__ void packAmgx(unsigned rows, View<D> v, double* values) {
  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= rows) return;
  constexpr int N = D + 2, B = N * N;
  double* diag = values + (i + v.row[i]) * B;
  for (int k = 0; k < B; ++k) diag[k] = v.diagonal[i * B + k];
  for (unsigned a = v.row[i]; a < v.row[i+1]; ++a)
    iluBlock<N>(v, i, a, values + (i + a + 1) * B);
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

static __global__ void amgxReport(const double* sums, int iterations, KrylovData* k) {
  k->iterations = iterations;
  k->relative = sums[0] > 0 ? sqrt(sums[1] / sums[0]) : sqrt(sums[1]);
  k->failed = !isfinite(sums[0]) || !isfinite(sums[1]) || !isfinite(k->relative);
  k->done = true;
}

class AmgxFlow {
  MPI_Comm comm;
  AMGX_config_handle config{};
  AMGX_resources_handle resources{};
  AMGX_matrix_handle matrix{};
  AMGX_solver_handle solver{};
  AMGX_vector_handle x{}, b{};
  std::vector<int> row, column, offsets;
  double* values = nullptr;
  int n, nnz;
  bool first = true;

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

 public:
  AmgxFlow(const Options& o, const Mesh& mesh, int width) {
    MPI_Comm_dup(MPI_Comm_f2c(o.mpiComm), &comm);
    if (mesh.offsets.back() > INT_MAX || size_t(o.points) + mesh.row[o.points] > INT_MAX)
      fail("32-bit block CSR index overflow.");
    offsets.assign(mesh.offsets.begin(), mesh.offsets.end());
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
    gpuErrChk(cudaMalloc(&values, size_t(nnz) * width * width * sizeof(double)));
    check(AMGX_initialize());
    std::ostringstream cfg;
    cfg.precision(17);
    cfg << "config_version=2, solver(main)=FGMRES, main:norm=L2, main:use_scalar_norm=1,"
           "main:monitor_residual=1, main:convergence=RELATIVE_INI, main:max_iters=" << o.steps
        << ", main:gmres_n_restart=" << o.window << ", main:tolerance=" << o.tolerance;
    if (o.amgx == 2)
      cfg << ", main:preconditioner(pc)=AMG, pc:algorithm=AGGREGATION, pc:selector=SIZE_2,"
             "pc:smoother=BLOCK_JACOBI, pc:presweeps=1, pc:postsweeps=1, pc:max_iters=1,"
             "pc:cycle=V, pc:coarse_solver=NOSOLVER, pc:min_coarse_rows=32, pc:max_levels=10";
    else
      cfg << ", main:preconditioner(pc)=BLOCK_JACOBI, pc:max_iters=1, pc:relaxation_factor=1";
    check(AMGX_config_create(&config, cfg.str().c_str()));
    check(AMGX_resources_create(&resources, config, &comm, 1, &device));
    check(AMGX_matrix_create(&matrix, resources, AMGX_mode_dDDI));
    check(AMGX_vector_create(&x, resources, AMGX_mode_dDDI));
    check(AMGX_vector_create(&b, resources, AMGX_mode_dDDI));
    check(AMGX_solver_create(&solver, resources, AMGX_mode_dDDI, config));
  }
  ~AmgxFlow() {
    check(AMGX_solver_destroy(solver));
    check(AMGX_vector_destroy(b));
    check(AMGX_vector_destroy(x));
    check(AMGX_matrix_destroy(matrix));
    check(AMGX_resources_destroy(resources));
    check(AMGX_config_destroy(config));
    check(AMGX_finalize());
    gpuErrChk(cudaFree(values));
    MPI_Comm_free(&comm);
  }

  template <int D>
  int solve(View<D> v, cudaStream_t stream) {
    constexpr int N = D + 2;
    packAmgx<<<blocks(n), threads, 0, stream>>>(n, v, values);
    gpuErrChk(cudaMemsetAsync(v.increment, 0, size_t(n) * N * sizeof(double), stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    if (first) {
      if (offsets.size() == 2) {
        check(AMGX_matrix_upload_all(matrix, n, nnz, N, N, row.data(), column.data(), values, nullptr));
      } else {
        AMGX_distribution_handle dist;
        check(AMGX_distribution_create(&dist, config));
        check(AMGX_distribution_set_32bit_colindices(dist, 1));
        check(AMGX_distribution_set_partition_data(dist, AMGX_DIST_PARTITION_OFFSETS, offsets.data()));
        check(AMGX_matrix_upload_distributed(matrix, offsets.back(), n, nnz, N, N, row.data(),
                                             column.data(), values, nullptr, dist));
        check(AMGX_distribution_destroy(dist));
      }
      check(AMGX_vector_bind(x, matrix));
      check(AMGX_vector_bind(b, matrix));
      row.clear();
      column.clear();
      column.shrink_to_fit();
      first = false;
    } else {
      check(AMGX_matrix_replace_coefficients(matrix, n, nnz, values, nullptr));
    }
    check(AMGX_solver_setup(solver, matrix));
    check(AMGX_vector_upload(b, n, N, v.residual));
    // Upload through the bound distributed manager to allocate and
    // permute the ghost tail. AMGX_vector_set_zero only sizes owned rows.
    check(AMGX_vector_upload(x, n, N, v.increment));
    check(AMGX_solver_solve_with_0_initial_guess(solver, b, x));
    AMGX_SOLVE_STATUS status;
    check(AMGX_solver_get_status(solver, &status));
    if (status != AMGX_SOLVE_SUCCESS && status != AMGX_SOLVE_NOT_CONVERGED)
      fail("linear solve failed or diverged");
    int iterations;
    check(AMGX_solver_get_iterations_number(solver, &iterations));
    check(AMGX_vector_download(x, v.increment));
    gpuErrChk(cudaDeviceSynchronize());
    return iterations;
  }
};
