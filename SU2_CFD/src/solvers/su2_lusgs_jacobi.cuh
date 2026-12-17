/*!
 * \file su2_lusgs_jacobi.cuh
 * \brief Fixed-sweep parallel block-Jacobi approximations of local LU-SGS triangles.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/*! \brief Forward computes y^(k+1) = D^-1 (x - L y^k), starting at y^0 = 0.
 * Backward computes z^(k+1) = y - D^-1 U z^k, starting at z^0 = y.
 * Only owned rows and off-diagonal blocks participate; peer couplings remain
 * in the Krylov matrix product. A null previous vector selects the first
 * forward update without reading uninitialized storage. */
template <int K, bool Forward, int D>
__global__ void jacobiLUSGS(View<D> v, unsigned points, const double* x, const double* previous,
                            const double* y, double* next) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= points || v.krylov->done) return;

  double work[K]{}, transformed[K]{}, block[K * K];
  if constexpr (Forward) {
    for (int k = 0; k < K; ++k) work[k] = x[i * K + k];
  }
  for (size_t a = v.row[i]; a < v.row[i + 1]; ++a) {
    if constexpr (Forward) {
      if (!previous) break;
    }
    const int idx = v.incident[a];
    const auto& edge = v.edges[abs(idx) - 1];
    const unsigned j = idx > 0 ? edge.right : edge.left;
    if (j >= points || (Forward ? j >= i : j <= i)) continue;
    iluBlock<K>(v, i, a, block);
    multiplyAdd<K>(block, previous + size_t(j) * K, Forward ? -1.0 : 1.0, work);
  }
  multiplyAdd<K>(v.inverse + i * K * K, work, 1.0, transformed);
  for (int k = 0; k < K; ++k)
    next[i * K + k] = Forward ? transformed[k] : y[i * K + k] - transformed[k];
}

/*! \brief Kernel boundaries synchronize every Jacobi update. Choose the initial
 * buffer from the sweep parity so forward always finishes in forwardResult,
 * backward always finishes in z, and neither phase needs a copy. */
template <int K, int D>
void solveLUSGSJacobi(View<D> v, unsigned points, unsigned sweeps, const double* x, double* z,
                      double* forwardResult, double* work, unsigned threads, cudaStream_t stream) {
  const unsigned grid = (points + threads - 1ul) / threads;
  double* next = sweeps % 2 ? forwardResult : work;
  double* other = sweeps % 2 ? work : forwardResult;
  const double* previous = nullptr;
  for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
    jacobiLUSGS<K, true, D><<<grid, threads, 0, stream>>>(v, points, x, previous, nullptr, next);
    previous = next;
    std::swap(next, other);
  }

  next = sweeps % 2 ? z : work;
  other = sweeps % 2 ? work : z;
  previous = forwardResult;
  for (unsigned sweep = 0; sweep < sweeps; ++sweep) {
    jacobiLUSGS<K, false, D><<<grid, threads, 0, stream>>>(v, points, nullptr, previous, forwardResult, next);
    previous = next;
    std::swap(next, other);
  }
}
