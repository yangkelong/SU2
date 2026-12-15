/*!
 * \file su2_least_squares.cuh
 * \brief Fixed-grid least-squares operators for flow and transported variables.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

// The scalar and velocity gradients share a symmetric geometry matrix.
// Pack its upper triangle by column, so only 3 (2D) or 6 (3D) values
// per stencil point are retained after initialization.
__device__ inline int packedIndex(int i, int j) {
  return j * (j + 1) / 2 + i;
}

template <int D>
__device__ void factorGeometry(double* a) {
  // Same triangular factorization and singular-cell policy as
  // computeGradientsLeastSquares.hpp. Compute (R^T R)^-1 once per grid.
  constexpr double eps = 0x1p-104;
  const double r11 = sqrt(fmax(a[0], eps)), r12 = a[1] / r11;
  const double r22 = sqrt(fmax(a[2] - r12 * r12, eps));
  double r13 = 0, r23 = 0, r33 = 1;
  if constexpr (D == 3) {
    r13 = a[3] / r11;
    r23 = a[4] / r22 - a[3] * r12 / (r11 * r22);
    r33 = sqrt(fmax(a[5] - r23 * r23 - r13 * r13, eps));
  }
  const double det = r11 * r22 * r33;
  if (!(det * det > eps)) {
    for (int k = 0; k < D * (D + 1) / 2; ++k) a[k] = 0;
    return;
  }
  const double inv = 1 / (det * det);
  const double x = r22 * r33, y = -r12 * r33, z = r12 * r23 - r13 * r22;
  const double u = r11 * r33, w = -r11 * r23, t = r11 * r22;
  a[0] = (x * x + y * y + z * z) * inv;
  a[1] = (y * u + z * w) * inv;
  a[2] = (u * u + w * w) * inv;
  if constexpr (D == 3) {
    a[3] = z * t * inv;
    a[4] = w * t * inv;
    a[5] = t * t * inv;
  }
}

template <int D, bool Setup>
__global__ void leastSquares(Options o, View<D> v, bool weighted, double* factors, double* result, int active) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  constexpr int entries = D * (D + 1) / 2;
  const int width = D + 1 + o.scalars + o.reconVars;
  double matrix[entries]{};
  if constexpr (!Setup)
    for (int k = 0; k < entries; ++k) matrix[k] = factors[i * entries + k];

  // For periodic points the donor contribution is added before solving.
  // Exclude donor-side edges lying on the interface to avoid duplication.
  const Face* pair = nullptr;
  if (o.periodic && v.periodicNode[i]) {
    for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a)
      if (v.faces[a].kind == Boundary::Periodic) pair = v.faces + a;
  }
  for (int row = 0; row < active; ++row) {
    double rhs[D]{};
    for (int side = 0; side < (pair ? 2 : 1); ++side) {
      const size_t center = side ? pair->neighbor : i;
      const auto* rot = side && pair->rotating ? pair->donorRotation : nullptr;
      for (unsigned a = v.row[center]; a < v.row[center + 1]; ++a) {
        const int e = v.incident[a];
        const size_t j = e > 0 ? v.edges[e - 1].right : v.edges[-e - 1].left;
        if (side && v.periodicNode[j]) continue;
        double dx[D]{}, norm = 0;
        for (int d = 0; d < D; ++d) {
          if (rot) {
            for (int k = 0; k < D; ++k)
              dx[d] += rot[3 * d + k] * (v.coord[j * D + k] - v.coord[center * D + k]);
          } else {
            dx[d] = v.coord[j * D + d] - v.coord[center * D + d];
          }
          norm += dx[d] * dx[d];
        }
        if (weighted && !(norm > 0)) continue;
        const double weight = weighted ? 1 / norm : 1;
        if constexpr (Setup) {
          for (int d = 0; d < D; ++d)
            for (int k = 0; k <= d; ++k) matrix[packedIndex(k, d)] += dx[k] * dx[d] * weight;
        } else {
          double jump = 0;
          if (rot && row < D) {
            for (int k = 0; k < D; ++k) jump += rot[3 * row + k] * (v.state[j].vel[k] - v.state[center].vel[k]);
          } else {
            jump = property(o, v, j, row) - property(o, v, center, row);
          }
          for (int d = 0; d < D; ++d) rhs[d] += dx[d] * (weight * jump);
        }
      }
    }
    if constexpr (!Setup) {
      for (int d = 0; d < D; ++d) {
        double value = 0;
        for (int k = 0; k < D; ++k)
          value += matrix[k < d ? packedIndex(k, d) : packedIndex(d, k)] * rhs[k];
        result[(i * width + row) * D + d] = value;
      }
    }
  }
  if constexpr (Setup) {
    factorGeometry<D>(matrix);
    for (int k = 0; k < entries; ++k) factors[i * entries + k] = matrix[k];
  }
}
