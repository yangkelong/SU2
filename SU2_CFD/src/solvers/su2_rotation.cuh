/*!
 * \file su2_rotation.cuh
 * \brief Rotational transformations for matched periodic conservative variables and Jacobians.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

namespace su2gpu {

template <int D>
__device__ inline void rotatePeriodicConservative(const double* rotation, const double* source, double* target) {
  constexpr int N = D + 2;
  double momentum[D]{};
  for (int row = 0; row < D; ++row)
    for (int col = 0; col < D; ++col) momentum[row] += rotation[row * 3 + col] * source[col + 1];
  target[0] = source[0];
  for (int d = 0; d < D; ++d) target[d + 1] = momentum[d];
  target[N - 1] = source[N - 1];
}

template <int D>
__device__ inline void rotatePeriodicJacobian(const double* rotation, const double* source, double* target) {
  constexpr int N = D + 2, B = N * N;
  double rows[B], result[B];
  for (int k = 0; k < B; ++k) rows[k] = source[k];
  for (int col = 0; col < N; ++col) {
    for (int row = 0; row < D; ++row) {
      double value = 0;
      for (int k = 0; k < D; ++k) value += rotation[row * 3 + k] * source[(k + 1) * N + col];
      rows[(row + 1) * N + col] = value;
    }
  }
  for (int row = 0; row < N; ++row) {
    result[row * N] = rows[row * N];
    for (int col = 0; col < D; ++col) {
      double value = 0;
      for (int k = 0; k < D; ++k) value += rotation[col * 3 + k] * rows[row * N + k + 1];
      result[row * N + col + 1] = value;
    }
    result[row * N + N - 1] = rows[row * N + N - 1];
  }
  for (int k = 0; k < B; ++k) target[k] = result[k];
}

}  // namespace su2gpu
