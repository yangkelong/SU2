/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// One disjoint line per thread. The CPU geometry supplies the linelets.
// Store the inverse Schur blocks in the existing diagonal workspace. This
// performs the factorization once per nonlinear iteration, not once per RHS.
struct LineView {
  const unsigned *offsets, *points;
  const int* edges;  // signed incidence from the current point to its predecessor
  const unsigned char* member;
  size_t count;
};

template <unsigned nv>
__device__ inline const double* LineBlock(Matrix<nv> mat, int id) {
  return mat.edgeJac + (2 * size_t(abs(id) - 1) + (id > 0)) * nv * nv;
}

template <unsigned nv>
__global__ void LineFactor(Matrix<nv> mat, LineView line, int* invalid) {
  const size_t l = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (l >= line.count) return;
  constexpr size_t b = nv * nv;
  for (auto p = line.offsets[l]; p < line.offsets[l + 1]; ++p) {
    const size_t i = line.points[p];
    double d[b];
    for (unsigned j = 0; j < b; ++j) d[j] = mat.diag[i * b + j];
    if (p != line.offsets[l]) {
      const int id = line.edges[p];
      double tmp[b];
      BlockProduct<nv>(LineBlock(mat, id), mat.lu + line.points[p - 1] * b, tmp, false);
      // Signed lower and upper Jacobians have opposite signs.
      for (double& a : tmp) a = -a;
      BlockProduct<nv>(tmp, LineBlock(mat, -id), d, true);
    }
    InvertBlock<nv>(d, mat.lu + i * b, invalid);
  }
}

template <unsigned nv, bool forward>
__device__ inline void LineStep(Matrix<nv> mat, LineView line, unsigned p, int id,
                                const double* rhs, double* z) {
  const size_t i = line.points[p];
  double b[nv]{};
  if (id) {
    const auto* a = LineBlock(mat, id);
    const auto* x = z + size_t(line.points[forward ? p - 1 : p + 1]) * nv;
    for (unsigned r = 0; r < nv; ++r) {
      double v = 0.;
      for (unsigned k = 0; k < nv; ++k) v += a[r*nv+k] * x[k];
      b[r] = id > 0 ? -v : v;
    }
  }
  if constexpr (forward)
    for (unsigned r = 0; r < nv; ++r) b[r] += rhs[i*nv+r];
  for (unsigned r = 0; r < nv; ++r) {
    double v = 0.;
    for (unsigned k = 0; k < nv; ++k) v += mat.lu[(i*nv+r)*nv+k] * b[k];
    if constexpr (forward) z[i*nv+r] = v;
    else z[i*nv+r] += v;
  }
}

template <unsigned nv>
__global__ void ApplyLinelet(Matrix<nv> mat, LineView line, const double* rhs, double* z, const KrylovData* data) {
  const size_t l = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (l >= line.count || data->done) return;
  const unsigned start = line.offsets[l], end = line.offsets[l + 1];
  for (unsigned p = start; p < end; ++p) LineStep<nv, true>(mat, line, p, line.edges[p], rhs, z);
  for (unsigned p = end - 1; p > start; --p) LineStep<nv, false>(mat, line, p - 1, -line.edges[p], rhs, z);
}
