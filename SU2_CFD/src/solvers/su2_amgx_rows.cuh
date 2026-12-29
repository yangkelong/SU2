/*!
 * \file su2_amgx_rows.cuh
 * \brief Block packing and correction projection shared by AmgX and the CUDA row regression.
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

// An inexact AMG solve can leave a correction even on an identity row.
// Project it before halo exchange and the native true-residual measurement.
template <int K>
__global__ void constrainAmgxIncrement(unsigned rows, const unsigned char* kind, double* increment) {
  const size_t i = size_t(blockDim.x) * blockIdx.x + threadIdx.x;
  if (i >= rows || !kind[i]) return;
  for (int k = 0; k < K; ++k) increment[i * K + k] = 0.0;
}
