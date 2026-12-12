/*!
 * \file su2_krylov.cuh
 * \brief Single-GPU, zero-initial-guess FGMRES for implicit Euler.
 * \version 8.6.0 "Harrier"
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cfloat>
#include <cmath>

namespace su2gpu {

struct KrylovData {
  static constexpr unsigned maxSteps = 32;
  unsigned iterations;
  double relative;
  int failed;
  bool done;

  double norm0, norm;
  double h[maxSteps][maxSteps + 1];  // Column first, followed by row.
  double correction[maxSteps], sn[maxSteps], cs[maxSteps], g[maxSteps + 1];
};

namespace fgmres {

constexpr unsigned threads = 256;

/*--- Only the last stage of a block reduction needs an atomic operation.
 * The consumer runs in the next kernel on the same stream. ---*/
__device__ inline void reduce(double sum, double* result) {
  __shared__ double partial[threads / 32];
  const unsigned lane = threadIdx.x % 32;
  for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (lane == 0) partial[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = lane < threads / 32 ? partial[lane] : 0.0;
    for (int offset = 16; offset; offset /= 2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) atomicAdd(result, sum);
  }
}

/*--- Each row of the launch grid evaluates a distinct projection. ---*/
static __global__ void dot(unsigned long size, const double* basis, const double* w, double* sums,
                           const KrylovData* data) {
  if (data->done) return;
  const auto* v = basis + blockIdx.y * size;
  double sum = 0.0;
  for (unsigned long j = blockIdx.x * threads + threadIdx.x; j < size; j += gridDim.x * threads)
    sum += v[j] * w[j];
  reduce(sum, sums + blockIdx.y);
}

static __global__ void initialize(double tol, KrylovData* data) {
  const double beta = sqrt(data->norm0);
  data->norm0 = data->norm = data->g[0] = beta;
  data->failed = !isfinite(beta);
  data->done = data->failed || beta < DBL_EPSILON || beta < tol * beta;
  data->relative = data->done ? beta : 1.0;
}

static __global__ void normalize(unsigned long size, const double* input, double* output, const KrylovData* data) {
  if (data->done) return;
  for (unsigned long j = blockIdx.x * threads + threadIdx.x; j < size; j += gridDim.x * threads)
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
                               bool last, KrylovData* data) {
  if (data->done) return;
  double sum = 0.0;
  for (unsigned long j = blockIdx.x * threads + threadIdx.x; j < size; j += gridDim.x * threads) {
    const double value = combination(size, j, i + 1, basis, weights, w[j], true);
    w[j] = value;
    if (last) sum += value * value;
  }
  if (last) reduce(sum, &data->h[i][i + 1]);
}

__device__ inline void rotate(double s, double c, double& x, double& y) {
  const double temp = c * x + s * y;
  y = c * y - s * x;
  x = temp;
}

/*--- One thread owns all scalar decisions. Keep the orthogonalization norm
 * before the rotations so the following normalization can consume it. ---*/
static __global__ void finishColumn(unsigned i, unsigned steps, double tol, KrylovData* data) {
  if (data->done) return;
  auto* h = data->h[i];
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
  data->iterations = i + 1;
  data->relative = beta / data->norm0;
  data->done = norm == 0.0 || beta < tol * data->norm0 || i + 1 == steps;
}

/*--- Overwrite the rotated RHS with the coefficients for the solution. ---*/
static __global__ void backsolve(KrylovData* data) {
  if (data->failed) return;
  for (int i = static_cast<int>(data->iterations) - 1; i >= 0; --i) {
    data->g[i] /= data->h[i][i];
    if (!isfinite(data->g[i])) {
      data->failed = 1;
      return;
    }
    for (int j = i - 1; j >= 0; --j) data->g[j] -= data->h[i][j] * data->g[i];
  }
}

static __global__ void update(unsigned long size, const double* directions, double* increment, const KrylovData* data) {
  if (data->failed || !data->iterations) return;
  for (unsigned long j = blockIdx.x * threads + threadIdx.x; j < size; j += gridDim.x * threads)
    increment[j] = combination(size, j, data->iterations, directions, data->g, 0.0, false);
}

}  // namespace fgmres

/*--- All work, including apply(v, z, w), runs on the captured stream. The host
 * enqueues the bounded sequence without inspecting a device scalar. Each
 * apply kernel must return when data->done, just like the kernels above. ---*/
template <class Apply>
void solveFGMRES(unsigned long size, unsigned steps, double tol, const double* rhs, double* increment, double* basis,
                 double* directions, KrylovData* data, cudaStream_t stream, Apply apply) {
  if (steps == 0 || steps > KrylovData::maxSteps || size == 0) {
    gpuErrChk(cudaErrorInvalidValue);
    return;
  }
  constexpr auto threads = fgmres::threads;
  const auto count = (size + threads - 1) / threads;
  const auto blocks = static_cast<unsigned>(count > 1024 ? 1024 : count);
  gpuErrChk(cudaMemsetAsync(data, 0, sizeof(*data), stream));
  gpuErrChk(cudaMemsetAsync(increment, 0, size * sizeof(double), stream));
  fgmres::dot<<<blocks, threads, 0, stream>>>(size, rhs, rhs, &data->norm0, data);
  fgmres::initialize<<<1, 1, 0, stream>>>(tol, data);
  fgmres::normalize<<<blocks, threads, 0, stream>>>(size, rhs, basis, data);

  for (unsigned i = 0; i < steps; ++i) {
    auto* v = basis + i * size;
    auto* w = v + size;
    apply(v, directions + i * size, w);

    const dim3 grid(blocks, i + 1);
    fgmres::dot<<<grid, threads, 0, stream>>>(size, basis, w, data->h[i], data);
    fgmres::project<<<blocks, threads, 0, stream>>>(size, i, basis, w, data->h[i], i < 5, data);
    if (i >= 5) {
      fgmres::dot<<<grid, threads, 0, stream>>>(size, basis, w, data->correction, data);
      fgmres::project<<<blocks, threads, 0, stream>>>(size, i, basis, w, data->correction, true, data);
    }
    fgmres::finishColumn<<<1, 1, 0, stream>>>(i, steps, tol, data);
    if (i + 1 < steps) fgmres::normalize<<<blocks, threads, 0, stream>>>(size, w, w, data);
  }
  fgmres::backsolve<<<1, 1, 0, stream>>>(data);
  fgmres::update<<<blocks, threads, 0, stream>>>(size, directions, increment, data);
  gpuErrChk(cudaPeekAtLastError());
}

}  // namespace su2gpu
