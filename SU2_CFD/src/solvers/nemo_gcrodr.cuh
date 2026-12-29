/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Flexible GCRO-DR for a changing matrix. V, Z, W, the residual, Hessenberg
// matrices, least-squares rotations and Ritz vectors remain on the device.
// Host control reads only the current dimensions and termination status.
// The projected eigensolve is optional and uses the CUDA dense solver.
#ifdef SU2_NEMO_CUSOLVER

struct GCState {
  double rhsNorm, start;
  unsigned count, iterations, retained;
  bool stop, breakdown;
};

// Re-orthogonalize A*Z and apply the same triangular change of coordinates
// to Z and W, so A*Z=V on entry to the next Arnoldi sweep.
__global__ void GCOrthogonalize(KrylovSystem s, double* w, unsigned j, unsigned i, const double* coeff) {
  const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= s.size) return;
  const auto a = row + i * s.size, b = row + j * s.size;
  s.basis[b] -= *coeff * s.basis[a];
  s.directions[b] -= *coeff * s.directions[a];
  w[b] -= *coeff * w[a];
}

__global__ void GCNormalize(KrylovSystem s, double* w, unsigned j, GCState* state) {
  const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const double norm = sqrt(s.data->squared);
  if (row >= s.size) return;
  if (!(norm > DBL_MIN) || !isfinite(norm)) {
    if (!row) state->breakdown = true;
    return;
  }
  const auto k = row + j * s.size;
  s.basis[k] /= norm;
  s.directions[k] /= norm;
  w[k] /= norm;
}

__global__ void GCProject(KrylovSystem s, unsigned k, double* r, GCState* state) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= s.size) return;
  if (i == 0) {
    state->rhsNorm = sqrt(s.data->squared);
    s.data->iterations = k;
  }
  r[i] = fgmres::combination(s.size, i, k, s.basis, s.data->g, s.rhs[i], true);
  s.increment[i] = fgmres::combination(s.size, i, k, s.directions, s.data->g, 0., false);
}

__global__ void GCStart(KrylovSystem s, unsigned k, double* qr, GCState* state, double tol) {
  auto* data = s.data;
  const double norm = sqrt(data->squared);
  // CSysSolve uses the norm of b, before the recycled projection.
  data->norm0 = state->rhsNorm;
  data->norm = state->start = norm;
  data->done = norm < DBL_EPSILON || norm < tol * data->norm0;
  data->failed = !isfinite(norm);
  if (data->failed) data->done = true;
  data->relative = data->norm0 > 0. ? norm / data->norm0 : norm;
  data->cycle = k;
  for (unsigned j = 0; j < s.stride; ++j) data->g[j] = j == k ? norm : 0.;
  for (unsigned j = 0; j < k; ++j) {
    s.h[j*s.stride+j] = qr[j * s.stride + j] = data->cs[j] = 1.;
    data->sn[j] = 0.;
  }
}

// Preserve the Arnoldi H before applying the least-squares Givens rotations.
__global__ void GCColumn(KrylovSystem s, unsigned j, double* target) {
  if (s.data->done) return;
  auto* h = s.h + j * s.stride;
  for (unsigned i = 0; i <= j; ++i) {
    target[i] = h[i];
    if (j >= 5) h[i] += s.data->correction[i];
  }
  target[j+1] = h[j+1];
  h[j+1] = sqrt(h[j+1]);
}

__global__ void GCCompleteVector(KrylovSystem s, unsigned j) {
  const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < s.size && s.data->cycle == j+1 && s.data->norm > 0.)
    s.basis[(j+1) * s.size + row] /= s.data->norm;
}

__global__ void GCResidual(KrylovSystem s, unsigned k, GCState* state) {
  const unsigned i = threadIdx.x;
  const auto* data = s.data;
  if (!i) {
    state->count = data->cycle;
    state->iterations = data->iterations;
    state->stop = data->done || data->failed;
  }
  if (i > data->cycle) return;
  double v = i == k ? state->start : 0.;
  for (unsigned j = 0; j < data->cycle; ++j) v -= s.h[j*s.stride+i]*data->g[j];
  s.data->correction[i] = v;
}

__global__ void GCRestart(KrylovSystem s, double* r) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < s.size) r[i] = fgmres::combination(s.size, i, s.data->cycle+1, s.basis, s.data->correction, 0., false);
}

__global__ void GCNext(KrylovData* data) {
  data->done = false;
  data->squared = 0.;
  for (unsigned i = 0; i <= data->cycle; ++i) data->correction[i] = 0.;
}

// The small harmonic Ritz pencil is H^T H p = lambda H^T V^T W p.
// Form its standard nonsymmetric form by partial pivoting in FP64. A
// rank-deficient pencil discards recycling but keeps the current solution.
__global__ void GCPencil(KrylovSystem s, const double* vw, unsigned k, unsigned m,
                         double* left, double* right, GCState* state) {
  const unsigned j = threadIdx.x;
  __shared__ unsigned pivot;
  __shared__ double scale, column[200];
  if (!j) {
    state->breakdown = false;
    state->retained = 0;
    scale = 0.;
  }
  if (j < m)
    for (unsigned i = 0; i < m; ++i) {
      double a = 0., b = 0.;
      for (unsigned r = 0; r <= m; ++r) {
        const double h = s.h[i*s.stride+r];
        a += h * (j < k ? vw[j*s.stride+r] : double(r == j));
        b += h * s.h[j*s.stride+r];
      }
      left[j*m+i] = a;
      right[j*m+i] = b;
    }
  __syncthreads();
  for (unsigned i = 0; i < m; ++i) {
    if (!j) {
      pivot = i;
      for (unsigned p = i+1; p < m; ++p)
        if (fabs(left[i*m+p]) > fabs(left[i*m+pivot])) pivot = p;
      const double v = fabs(left[i*m+pivot]);
      scale = fmax(scale, v);
      if (!(v > m * DBL_EPSILON * scale)) state->breakdown = true;
    }
    __syncthreads();
    if (state->breakdown) return;
    if (j < m && pivot != i) {
      for (unsigned p = 0; p < 2; ++p) {
        auto* a = (p ? right : left) + j*m;
        const double v = a[pivot];
        a[pivot] = a[i];
        a[i] = v;
      }
    }
    __syncthreads();
    if (j < m) column[j] = left[i*m+j];
    __syncthreads();
    if (j < m) {
      for (unsigned p = 0; p < 2; ++p) {
        auto* a = (p ? right : left) + j*m;
        a[i] /= column[i];
        for (unsigned r = 0; r < m; ++r)
          if (r != i) a[r] -= column[r] * a[i];
      }
    }
    __syncthreads();
  }
}


// cuSOLVER returns real right eigenvectors in consecutive columns, with
// [Re(v),Im(v)] occupying both columns of a complex-conjugate pair.
// Choose the smallest |Re(lambda)|. Orthogonalize H P and update P with
// the same transformations: Q = H (P R^-1). Only the small dense problem
// is serial, never the operations on the full CFD vectors.
__global__ void GCSelect(KrylovSystem s, unsigned m, unsigned d, const double2* eig, const double* vr,
                         double* p, double* q, GCState* state) {
  bool used[200] = {};
  unsigned k = 0;
  unsigned previous = m;
  while (k < d && k + 1 < m) {
    unsigned a = m;
    for (unsigned j = 0; j < m; ++j)
      if (!used[j] && eig[j].y >= 0. && (a == m || fabs(eig[j].x) < fabs(eig[a].x))) a = j;
    if (a == m) break;
    used[a] = true;
    const unsigned last = previous;
    previous = a;
    if (last < m && hypot(eig[a].x - eig[last].x, eig[a].y + eig[last].y) <
                        1.e-3 * hypot(eig[a].x, eig[a].y)) continue;
    const bool pair = fabs(eig[a].y) > 1.e-2 * fabs(eig[a].x);
    // Retain an entire conjugate pair where possible, leave at least
    // one Arnoldi direction free, and never access a non-existent column.
    if (pair && (a + 1 >= m || k + 2 >= s.stride - 1)) continue;
    for (unsigned part = 0; part <= unsigned(pair); ++part) {
      double* x = p + k*s.stride;
      double* y = q + k*s.stride;
      for (unsigned j = 0; j < m; ++j) x[j] = vr[(a+part)*m+j];
      for (unsigned i = 0; i <= m; ++i) {
        double v = 0.;
        for (unsigned j = 0; j < m; ++j) v += s.h[j*s.stride+i] * x[j];
        y[i] = v;
      }
      for (unsigned pass = 0; pass < 2; ++pass)
        for (unsigned j = 0; j < k; ++j) {
          double h = 0.;
          for (unsigned i = 0; i <= m; ++i) h += y[i] * q[j*s.stride+i];
          for (unsigned i = 0; i < m; ++i) x[i] -= h * p[j*s.stride+i];
          for (unsigned i = 0; i <= m; ++i) y[i] -= h * q[j*s.stride+i];
        }
      double length = 0.;
      for (unsigned i = 0; i <= m; ++i) length = hypot(length, y[i]);
      if (!(length > DBL_MIN) || !isfinite(length)) break;
      for (unsigned i = 0; i < m; ++i) x[i] /= length;
      for (unsigned i = 0; i <= m; ++i) y[i] /= length;
      ++k;
    }
  }
  state->retained = k;
}

__global__ void GCTransform(KrylovSystem s, unsigned columns, const double* a, const double* first,
                            unsigned split, const double* rest, double* dest) {
  const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= s.size) return;
  const auto* x = a + blockIdx.y * s.stride;
  double value = 0.;
  for (unsigned j = 0; j < columns; ++j)
    value += x[j] * (j < split ? first : rest)[j * s.size + row];
  dest[blockIdx.y * s.size + row] = value;
}

class GCRODR {
  const unsigned m, d;
  unsigned k = 0;
  Buffer<double> w, tmp, residual, qr, vw, left, right, vectors, p, q;
  Buffer<double2> eigenvalues;
  Buffer<GCState> state{1};
  Buffer<int> info{1};
  struct Dense {
    cusolverDnHandle_t handle{};
    cusolverDnParams_t params{};
    std::unique_ptr<Buffer<unsigned char>> device;
    std::vector<unsigned char> host;
    ~Dense() {
      if (params) cusolverDnDestroyParams(params);
      if (handle) cusolverDnDestroy(handle);
    }
  } dense;

  static void CheckDense(cusolverStatus_t code) {
    if (code != CUSOLVER_STATUS_SUCCESS)
      throw std::runtime_error("NEMO FGCRODR cuSOLVER status " + std::to_string(int(code)));
  }

  void Ritz(KrylovSystem s, unsigned n, GCState& current) {
    GCPencil<<<1,256>>>(s, vw.data, k, n, left.data, right.data, state.data);
    state.Read(&current);
    if (current.breakdown) return;
    constexpr auto no = CUSOLVER_EIG_MODE_NOVECTOR, yes = CUSOLVER_EIG_MODE_VECTOR;
    constexpr auto r = CUDA_R_64F, c = CUDA_C_64F;
    size_t db = 0, hb = 0;
    CheckDense(cusolverDnXgeev_bufferSize(dense.handle, dense.params, no, yes, n, r, right.data, n,
                c, eigenvalues.data, r, nullptr, 1, r, vectors.data, n, r, &db, &hb));
    if (!dense.device || db > dense.device->bytes) {
      dense.device = std::make_unique<Buffer<unsigned char>>(db);
      // The cuSOLVER balancing kernel reads padded workspace lanes even
      // for a partially filled final Arnoldi cycle. Initialize on growth.
      if (db) Check(cudaMemsetAsync(dense.device->data, 0, db), "Xgeev workspace padding");
    }
    if (hb > dense.host.size()) dense.host.resize(hb);
    CheckDense(cusolverDnXgeev(dense.handle, dense.params, no, yes, n, r, right.data, n, c, eigenvalues.data,
                r, nullptr, 1, r, vectors.data, n, r, dense.device->data, db, dense.host.data(), hb, info.data));
    int rc;
    info.Read(&rc);
    if (rc) throw std::runtime_error("NEMO FGCRODR cuSOLVER Xgeev info " + std::to_string(rc));
    GCSelect<<<1,1>>>(s, n, d, eigenvalues.data, vectors.data, p.data, q.data, state.data);
    state.Read(&current);
  }

 public:
  GCRODR(size_t size, const Options& opt)
      : m(opt.window), d(opt.deflation), w(size * (d+1)), tmp(size * (d+1)), residual(size),
        qr(m*(m+1)), vw((m+1)*(d+1)), left(m*m), right(m*m), vectors(m*m),
        p((m+1)*(d+1)), q((m+1)*(d+1)), eigenvalues(m) {
    if (d) {
      Check(cudaMemsetAsync(p.data, 0, p.bytes), "FGCRODR P");
      Check(cudaMemsetAsync(q.data, 0, q.bytes), "FGCRODR Q");
      CheckDense(cusolverDnCreate(&dense.handle));
      CheckDense(cusolverDnCreateParams(&dense.params));
    }
    std::printf("[CUDA_NEMO] FGCRODR deflation=%u eigensolver=%s\n", d, d ? "cuSOLVER" : "NONE");
  }

  template <class Precondition, class Product>
  void Solve(Halo& halo, KrylovSystem s, const Options& opt, Precondition precondition, Product product) {
    constexpr unsigned t = fgmres::threads;
    auto* data = s.data;
    GCState current{};
    auto* r = residual.data;
    auto* v = s.basis;
    auto* z = s.directions;
    auto zero = [&](void* a, size_t n) { Check(cudaMemsetAsync(a, 0, n), "FGCRODR reset"); };
    auto dot = [&](unsigned n, const double* x, const double* y, double* out) {
      if (!s.partials) zero(out, n * sizeof(double));
      fgmres::dots(s, n, x, y, out);
      halo.Sum(out, n);
    };
    zero(data, sizeof(KrylovData));
    zero(state.data, state.bytes);
    for (unsigned j = 0; j < k; ++j) {
      auto* u = v + j*s.size;
      product(z + j*s.size, u);
      for (unsigned i = 0; i < j; ++i) {
        dot(1, v + i*s.size, u, &data->squared);
        GCOrthogonalize<<<s.grid,t>>>(s, w.data, j, i, &data->squared);
      }
      dot(1, u, u, &data->squared);
      GCNormalize<<<s.grid,t>>>(s, w.data, j, state.data);
    }
    if (k) {
      state.Read(&current);
      if (current.breakdown) k = 0;
    }
    dot(1, s.rhs, s.rhs, &data->squared);
    if (k) dot(k, v, s.rhs, data->g);
    GCProject<<<s.grid,t>>>(s, k, r, state.data);
    current.iterations = k;
    while (current.iterations < opt.steps) {
      const auto length = std::min(m, k + opt.steps - current.iterations);
      zero(qr.data, qr.bytes);
      zero(s.h, qr.bytes);
      dot(1, r, r, &data->squared);
      GCStart<<<1,1>>>(s, k, qr.data, state.data, opt.tolerance);
      fgmres::normalize<<<s.grid,t>>>(s.size, r, v + k*s.size, data);
      for (unsigned j = k; j < length; ++j) {
        auto* u = v + (j+1)*s.size;
        precondition(v + j*s.size, z + j*s.size);
        product(z + j*s.size, u);
        const unsigned passes = j < 5 ? 1 : 2;
        auto* norm2 = s.column(j) + j+1;
        for (unsigned pass = 0; pass < passes; ++pass) {
          auto* weights = pass ? data->correction : s.column(j);
          dot(j+1, v, u, weights);
          const bool last = pass+1 == passes;
          fgmres::project<<<s.grid,t>>>(s.size, j, v, u, weights, last, norm2, data, s.partials);
          if (last) fgmres::finishReduction(s, 1, norm2);
        }
        halo.Sum(norm2, 1);
        auto* column = qr.data + j*s.stride;
        GCColumn<<<1,1>>>(s, j, column);
        fgmres::finishColumn<<<1,1>>>(j, j < d ? 0. : opt.tolerance, column, data);
        GCCompleteVector<<<s.grid,t>>>(s, j);
      }
      fgmres::backsolve<<<1,1>>>(data, qr.data, s.stride);
      fgmres::update<<<s.grid,t>>>(s.size, z, s.increment, data);
      GCResidual<<<1,256>>>(s, k, state.data);
      GCRestart<<<s.grid,t>>>(s, r);
      state.Read(&current);
      const unsigned n = current.count;
      if (n <= k) break;
      GCNext<<<1,1>>>(data);
      const bool finish = current.stop || current.iterations >= opt.steps;
      if (d) {
        for (unsigned j = 0; j < k; ++j)
          dot(n+1, v, w.data + j*s.size, vw.data + j*s.stride);
        if (halo.Root()) Ritz(s, n, current);
        halo.Broadcast(current.retained, p.data, q.data, s.stride);
        const unsigned retained = current.retained;
        if (std::getenv("SU2_NEMO_LINEAR_REPORT") && halo.Root())
          std::printf("[CUDA_NEMO_GCRODR] used=%u length=%u retained=%u breakdown=%u\n",
                      k, n, retained, unsigned(current.breakdown));
        if (retained) {
          auto transform = [&](unsigned cols, const double* a, double* dst, unsigned split, const double* rest) {
            GCTransform<<<dim3(s.grid,retained),t>>>(s, cols, a, dst, split, rest, tmp.data);
            Check(cudaMemcpyAsync(dst, tmp.data, retained*s.size*sizeof(double), cudaMemcpyDeviceToDevice),
                  "FGCRODR recycle");
          };
          transform(n, p.data, w.data, k, v);
          transform(n, p.data, z, n, z);
          if (!finish) transform(n+1, q.data, v, n+1, v);
        }
        k = retained;
      }
      if (finish) break;
    }
    fgmres::beginCheck<<<1,1>>>(data);
    product(s.increment, r);
    fgmres::residual<<<s.grid,t>>>(s.size, s.rhs, r, r, data);
    dot(1, r, r, &data->squared);
    fgmres::finishCheck<<<1,1>>>(data);
    Check(cudaGetLastError(), "FGCRODR");
  }
};
#endif
