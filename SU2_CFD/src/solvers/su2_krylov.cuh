/*!
 * \file su2_krylov.cuh
 * \brief Resident FGMRES and restarted FGMRES with optional peer reductions.
 * \version 8.6.0 "Harrier"
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace su2gpu {

struct KrylovData {
  static constexpr unsigned maxSteps = 1000;  // Same subspace limit as CPU SU2.
  unsigned iterations, cycle;
  double relative, checkedRelative;  //!< Keep the Krylov estimate intact for adaptive CFL.
  int failed;
  bool done;

  double norm0, norm;
  double squared;
  double correction[maxSteps], sn[maxSteps], cs[maxSteps], g[maxSteps + 1];
};

/*--- The caller owns the storage. H is column-major and only the current
 * restart window is allocated, even when the total iteration budget is large. ---*/
struct KrylovSystem {
  size_t size;
  double *basis, *directions, *increment, *h;
  const double* rhs;
  KrylovData* data;
  cudaStream_t stream;
  unsigned grid, stride;
  // Optional [window][grid] scratch owned by this system, reused in stream order.
  // Null selects the original atomic reduction, including for legacy callers.
  double* partials = nullptr;
  double* column(unsigned i) const { return h + size_t(i) * stride; }
};

namespace fgmres {

constexpr unsigned threads = 256;

/*--- Fixed warp tree, then one warp over the eight warp sums. Only thread 0
 * consumes the result. All threads in the block must participate. ---*/
__device__ inline double blockSum(double sum) {
  __shared__ double partial[threads / 32];
  const unsigned lane = threadIdx.x % 32;
  for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (lane == 0) partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = lane < threads / 32 ? partial[lane] : 0.0;
    for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  return sum;
}

__device__ inline void reduce(double sum, double* result, double* partials = nullptr) {
  sum = blockSum(sum);
  if (threadIdx.x == 0) {
    if (partials)
      partials[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
    else
      atomicAdd(result, sum);
  }
}

// One independent block per scalar. Neither producer completion order nor
// scheduling of different rows can change the addition order. Never consume
// stale partials when the solver has already stopped (also under graph replay).
static __global__ void fold(const double* partials, unsigned count, double* result, const KrylovData* data) {
  if (data->done) return;
  const auto* row = partials + size_t(blockIdx.x) * count;
  double sum = 0.0;
  for (size_t i = threadIdx.x; i < count; i += threads) sum += row[i];
  sum = blockSum(sum);
  if (threadIdx.x == 0) result[blockIdx.x] = sum;
}

inline void finishReduction(const KrylovSystem& s, unsigned count, double* out) {
  if (s.partials) fold<<<count, threads, 0, s.stream>>>(s.partials, s.grid, out, s.data);
}

/*--- Each row of the launch grid evaluates a distinct projection. ---*/
static __global__ void dot(unsigned long size, const double* basis, const double* w, double* sums,
                           const KrylovData* data, double* partials) {
  if (data->done) return;
  const auto* v = basis + blockIdx.y * size;
  double sum = 0.0;
  for (unsigned long j = size_t(blockIdx.x) * threads + threadIdx.x; j < size; j += size_t(gridDim.x) * threads)
    sum += v[j] * w[j];
  reduce(sum, sums + blockIdx.y, partials);
}

inline void dots(const KrylovSystem& s, unsigned count, const double* v, const double* w, double* out) {
  dot<<<dim3(s.grid, count), threads, 0, s.stream>>>(s.size, v, w, out, s.data, s.partials);
  finishReduction(s, count, out);
}

static __global__ void residual(size_t size, const double* rhs, const double* ax, double* r,
                                const KrylovData* data) {
  if (data->done) return;
  for (size_t j = size_t(blockIdx.x) * threads + threadIdx.x; j < size; j += size_t(gridDim.x) * threads)
    r[j] = rhs[j] - ax[j];
}

static __global__ void initialize(double tol, bool first, KrylovData* data) {
  data->cycle = 0;
  if (data->done) return;
  const double beta = sqrt(data->squared);
  if (first) data->norm0 = beta;
  data->norm = data->g[0] = beta;
  data->failed = !isfinite(beta);
  data->done = data->failed || beta < DBL_EPSILON || beta < tol * data->norm0;
  data->relative = data->done ? beta : beta / data->norm0;
}

static __global__ void normalize(unsigned long size, const double* input, double* output, const KrylovData* data) {
  if (data->done) return;
  for (unsigned long j = size_t(blockIdx.x) * threads + threadIdx.x; j < size; j += size_t(gridDim.x) * threads)
    output[j] = input[j] / data->norm;
}

/*--- Accumulate four products at a time, matching CSysSolve::LinearCombinationImpl. ---*/
__device__ inline double combination(unsigned long size, unsigned long j, unsigned count, const double* vectors,
                                     const double* weights, double value, bool subtract) {
  for (unsigned k = 0; k < count; k += 4) {
    double sum = 0.0;
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r)
      if (k + r < count) sum += vectors[(k + r) * size + j] * weights[k + r];
    value += subtract ? -sum : sum;
  }
  return value;
}

/*--- Classical Gram-Schmidt. Accumulate the norm on the final pass only.
 * h[i][i+1] is disjoint from the dot products in h[i][0..i]. ---*/
static __global__ void project(unsigned long size, unsigned i, const double* basis, double* w, const double* weights,
                               bool last, double* norm2, KrylovData* data, double* partials) {
  if (data->done) return;
  double sum = 0.0;
  for (unsigned long j = size_t(blockIdx.x) * threads + threadIdx.x; j < size; j += size_t(gridDim.x) * threads) {
    const double value = combination(size, j, i + 1, basis, weights, w[j], true);
    w[j] = value;
    if (last) sum += value * value;
  }
  if (last) reduce(sum, norm2, partials);
}

__device__ inline void rotate(double s, double c, double& x, double& y) {
  const double temp = c * x + s * y;
  y = c * y - s * x;
  x = temp;
}

/*--- One thread owns all scalar decisions. Keep the orthogonalization norm
 * before the rotations so the following normalization can consume it. ---*/
static __global__ void finishColumn(unsigned i, double tol, double* h, KrylovData* data) {
  if (data->done) return;
  const double norm = sqrt(h[i + 1]);
  data->norm = norm;
  if (i >= 5) {
    for (unsigned k = 0; k <= i; ++k) {
      h[k] += data->correction[k];
      data->correction[k] = 0.0;
    }
  }
  for (unsigned k = 0; k < i; ++k) rotate(data->sn[k], data->cs[k], h[k], h[k + 1]);

  const double x = h[i];
  const double radius = hypot(x, norm);
  if (!(radius > 0.0) || !isfinite(radius)) {
    data->failed = 1;
    data->done = true;
    return;
  }
  /*--- A vanishing orthogonal component with a nonzero pivot exactly
   * solves this reduced system. Do not normalize the zero vector. ---*/
  h[i] = radius;
  h[i + 1] = 0.0;
  data->cs[i] = x / radius;
  data->sn[i] = norm / radius;
  rotate(data->sn[i], data->cs[i], data->g[i], data->g[i + 1]);
  const double beta = fabs(data->g[i + 1]);
  data->cycle = i + 1;
  ++data->iterations;
  data->relative = beta / data->norm0;
  data->done = norm == 0.0 || beta < tol * data->norm0;
}

/*--- Overwrite the rotated RHS with the coefficients for the solution. ---*/
static __global__ void backsolve(KrylovData* data, const double* h, unsigned stride) {
  if (data->failed) return;
  for (int i = static_cast<int>(data->cycle) - 1; i >= 0; --i) {
    data->g[i] /= h[i * stride + i];
    if (!isfinite(data->g[i])) {
      data->failed = 1;
      return;
    }
    for (int j = i - 1; j >= 0; --j) data->g[j] -= h[i * stride + j] * data->g[i];
  }
}

static __global__ void update(unsigned long size, const double* directions, double* increment, const KrylovData* data) {
  if (data->failed || !data->cycle) return;
  for (unsigned long j = size_t(blockIdx.x) * threads + threadIdx.x; j < size; j += size_t(gridDim.x) * threads)
    increment[j] = combination(size, j, data->cycle, directions, data->g, increment[j], false);
}

// An early-exit flag suppresses all subsequent matrix products. Clear it
// for this one final multiplication without touching the actual increment.
static __global__ void beginCheck(KrylovData* data) {
  data->done = false;
  data->squared = 0.0;
}

static __global__ void finishCheck(KrylovData* data) {
  const double norm = sqrt(data->squared);
  data->checkedRelative = data->norm0 > 0.0 ? norm / data->norm0 : norm;
  data->failed |= !isfinite(data->checkedRelative);
  data->done = true;
}

}  // namespace fgmres

/*--- Both single-device graph capture and partitioned execution use the
 * same Arnoldi recurrence. apply(i, true) multiplies the accumulated solution
 * without preconditioning it, including the halo exchange at each restart. ---*/
template <class Each, class Apply, class Sum>
void solveFGMRES(unsigned steps, unsigned window, double tol, bool check, Each each, Apply apply, Sum sum) {
  constexpr unsigned t = fgmres::threads;
  each([](KrylovSystem s) {
    gpuErrChk(cudaMemsetAsync(s.data, 0, sizeof(KrylovData), s.stream));
    gpuErrChk(cudaMemsetAsync(s.increment, 0, s.size * sizeof(double), s.stream));
  });
  for (unsigned remaining = steps; remaining;) {
    const bool first = remaining == steps;
    const unsigned length = std::min(window, remaining);
    if (!first) apply(0, true);
    each([&](KrylovSystem s) {
      if (!first) {
        fgmres::residual<<<s.grid, t, 0, s.stream>>>(s.size, s.rhs, s.basis, s.basis, s.data);
        gpuErrChk(cudaMemsetAsync(&s.data->squared, 0, sizeof(double), s.stream));
        gpuErrChk(cudaMemsetAsync(s.data->g, 0, (length + 1) * sizeof(double), s.stream));
      }
      gpuErrChk(cudaMemsetAsync(s.h, 0, size_t(length) * s.stride * sizeof(double), s.stream));
      auto* r = first ? s.rhs : s.basis;
      fgmres::dots(s, 1, r, r, &s.data->squared);
    });
    sum(1, [](KrylovSystem s) { return &s.data->squared; });
    each([&](KrylovSystem s) {
      fgmres::initialize<<<1, 1, 0, s.stream>>>(tol, first, s.data);
      fgmres::normalize<<<s.grid, t, 0, s.stream>>>(s.size, first ? s.rhs : s.basis, s.basis, s.data);
    });
    for (unsigned i = 0; i < length; ++i) {
      apply(i, false);
      const unsigned passes = i < 5 ? 1 : 2;
      for (unsigned pass = 0; pass < passes; ++pass) {
        auto field = [=](KrylovSystem s) { return pass ? s.data->correction : s.column(i); };
        each([&](KrylovSystem s) {
          auto* w = s.basis + (i + 1) * s.size;
          fgmres::dots(s, i + 1, s.basis, w, field(s));
        });
        sum(i + 1, field);
        each([&](KrylovSystem s) {
          auto* w = s.basis + (i + 1) * s.size;
          const bool last = pass + 1 == passes;
          auto* norm2 = s.column(i) + i + 1;
          fgmres::project<<<s.grid, t, 0, s.stream>>>(s.size, i, s.basis, w, field(s), last, norm2, s.data,
                                                     s.partials);
          if (last) fgmres::finishReduction(s, 1, norm2);
        });
      }
      sum(1, [=](KrylovSystem s) { return s.column(i) + i + 1; });
      each([&](KrylovSystem s) {
        fgmres::finishColumn<<<1, 1, 0, s.stream>>>(i, tol, s.column(i), s.data);
        auto* w = s.basis + (i + 1) * s.size;
        if (i + 1 < length) fgmres::normalize<<<s.grid, t, 0, s.stream>>>(s.size, w, w, s.data);
      });
    }
    each([](KrylovSystem s) {
      fgmres::backsolve<<<1, 1, 0, s.stream>>>(s.data, s.h, s.stride);
      fgmres::update<<<s.grid, t, 0, s.stream>>>(s.size, s.directions, s.increment, s.data);
    });
    remaining -= length;
  }
  if (check) {
    each([](KrylovSystem s) { fgmres::beginCheck<<<1, 1, 0, s.stream>>>(s.data); });
    apply(0, true);
    each([](KrylovSystem s) {
      fgmres::residual<<<s.grid, t, 0, s.stream>>>(s.size, s.rhs, s.basis, s.basis, s.data);
      fgmres::dots(s, 1, s.basis, s.basis, &s.data->squared);
    });
    sum(1, [](KrylovSystem s) { return &s.data->squared; });
    each([](KrylovSystem s) { fgmres::finishCheck<<<1, 1, 0, s.stream>>>(s.data); });
  }
  gpuErrChk(cudaPeekAtLastError());
}

}  // namespace su2gpu
