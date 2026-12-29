/*!
 * \file su2_report.cuh
 * \brief Device reduction of Euler residuals and local pseudo-time steps.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cmath>

namespace su2gpu {

struct Partial {
  double squares[5], maximum[5], dtMin, dtMax;
  unsigned location[5];
  int failed;
};

namespace statistics {

constexpr unsigned threads = 128;

template <int D>
__device__ inline void merge(Partial& a, const Partial& b) {
  for (int k = 0; k < D + 2; ++k) {
    a.squares[k] += b.squares[k];
    /*--- Equal maxima use the first local point, independent of block order. ---*/
    if (a.maximum[k] < b.maximum[k] || (a.maximum[k] == b.maximum[k] && b.location[k] < a.location[k])) {
      a.maximum[k] = b.maximum[k];
      a.location[k] = b.location[k];
    }
  }
  a.dtMin = fmin(a.dtMin, b.dtMin);
  a.dtMax = fmax(a.dtMax, b.dtMax);
  a.failed |= b.failed;
}

/*--- All 128 threads participate, including unused lanes in the last block. ---*/
template <int D>
__device__ inline void reduce(Partial* shared) {
  for (unsigned stride = threads / 2; stride; stride /= 2) {
    __syncthreads();
    if (threadIdx.x < stride) merge<D>(shared[threadIdx.x], shared[threadIdx.x + stride]);
  }
}

}  // namespace statistics

template <int D>
__global__ void reducePoints(Options o, const double* residual, const double* rawDt, Partial* partial,
                             const unsigned char* overset) {
  __shared__ Partial shared[statistics::threads];
  const unsigned long i = blockIdx.x * statistics::threads + threadIdx.x;
  Partial local{};
  local.dtMin = 1e30;
  for (int k = 0; k < D + 2; ++k) local.location[k] = ~0u;
  if (i < o.points) {
    // Time-step statistics retain the native all-owned-point convention.
    local.dtMin = local.dtMax = rawDt[i];
    local.failed = !isfinite(rawDt[i]) || rawDt[i] < 0.0;
  }
  if (i < o.points && (!overset || !overset[i])) {
    for (int k = 0; k < D + 2; ++k) {
      const double r = fabs(residual[i * (D + 2) + k]);
      local.squares[k] = r * r;
      local.maximum[k] = r;
      local.location[k] = static_cast<unsigned>(i);
    }
  }
  shared[threadIdx.x] = local;
  statistics::reduce<D>(shared);
  if (threadIdx.x == 0) partial[blockIdx.x] = shared[0];
}

template <int D>
__global__ void finishReport(Options o, const Partial* partial, unsigned blocks, const KrylovData* data,
                             Report* report) {
  __shared__ Partial shared[statistics::threads];
  Partial local{};
  local.dtMin = 1e30;
  for (int k = 0; k < D + 2; ++k) local.location[k] = ~0u;
  for (unsigned i = threadIdx.x; i < blocks; i += statistics::threads) statistics::merge<D>(local, partial[i]);
  shared[threadIdx.x] = local;
  statistics::reduce<D>(shared);
  if (threadIdx.x != 0) return;

  const auto& total = shared[0];
  const auto count = o.overset ? o.solvePoints : o.points;
  report->solvePoints = count;
  // Empty SOLVE sets are valid on individual partitions. Do not floor a
  // local norm or maximum until the final overset reduction has run.
  const double floor = o.overset && (o.devices > 1 || o.amgx) ? 0.0 : o.epsilon * o.epsilon;
  bool failed = total.failed || o.points == 0;
  for (int k = 0; k < D + 2; ++k) {
    const double rms = count ? sqrt(total.squares[k] / count) : 0.0;
    /*--- Check before flooring, since fmax would conceal NaN. ---*/
    failed |= !isfinite(rms) || rms > 1e20;
    report->rms[k] = fmax(floor, rms);
    report->maximum[k] = fmax(floor, total.maximum[k]);
    report->location[k] = count ? total.location[k] : 0;
  }
  report->dtMin = total.dtMin;
  report->dtMax = total.dtMax;
  if (data) {
    report->linearSteps = data->iterations;
    report->cflLinearResidual = data->relative;
    report->linearResidual = o.checkLinearResidual && !o.amgx ? data->checkedRelative : data->relative;
    failed |= data->failed || !isfinite(data->relative);
  }
  if (failed) report->failed = 1;
}

/*--- Optional two-pass sum over owned points only. Reuse the completed flow
 * reduction's scratch space. Raw sums can be combined across unequal MPI
 * partitions before dividing by the global point count, with no local floor. ---*/
template <int K, bool Finish, class Result>
__global__ void volumeResidualSquares(unsigned count, const double* residual, const double* volume,
                                      Partial* partial, Result* report, const unsigned char* overset) {
  static_assert(K <= 5, "Partial::squares holds up to five equations");
  __shared__ double sums[K][statistics::threads];
  const unsigned t = threadIdx.x;
  double local[K]{};
  if constexpr (Finish) {
    for (unsigned i = t; i < count; i += blockDim.x)
      for (int k = 0; k < K; ++k) local[k] += partial[i].squares[k];
  } else {
    const size_t i = size_t(blockIdx.x) * blockDim.x + t;
    if (i < count && (!overset || !overset[i])) {
      const double vol = volume[i];
      for (int k = 0; k < K; ++k) {
        const double value = vol > 0 && isfinite(vol) ? residual[i * K + k] / vol : INFINITY;
        local[k] = value * value;
      }
    }
  }
  for (int k = 0; k < K; ++k) sums[k][t] = local[k];
  for (unsigned stride = statistics::threads / 2; stride; stride /= 2) {
    __syncthreads();
    if (t < stride)
      for (int k = 0; k < K; ++k) sums[k][t] += sums[k][t + stride];
  }
  if (!t) {
    for (int k = 0; k < K; ++k) {
      if constexpr (Finish) report->volumeSquares[k] = sums[k][0];
      else partial[blockIdx.x].squares[k] = sums[k][0];
    }
  }
}

}  // namespace su2gpu
