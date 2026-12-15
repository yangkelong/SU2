/*!
 * \file su2_periodic.cuh
 * \brief Matched periodic gradient and scalar operators.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#pragma once

/*--- Rotate spatial derivatives of each scalar and both indices of the
 * velocity gradient. Periodic flow includes up to two turbulence variables. ---*/
template <int D>
__device__ void rotateGradients(int width, const double* rotation, const double* grad, double* result) {
  for (int k = 0; k < width; ++k) {
    for (int d = 0; d < D; ++d) {
      double value = 0;
      for (int a = 0; a < D; ++a) value += rotation[d * 3 + a] * grad[k * D + a];
      result[k * D + d] = value;
    }
  }
  for (int d = 0; d < D; ++d) {
    double column[D];
    for (int k = 0; k < D; ++k) column[k] = result[k * D + d];
    for (int k = 0; k < D; ++k) {
      double value = 0;
      for (int a = 0; a < D; ++a) value += rotation[k * 3 + a] * column[a];
      result[k * D + d] = value;
    }
  }
}

/*--- Green-Gauss communication adds partial integrals before the single
 * division by the complete periodic control volume. ---*/
template <int D>
__global__ void completePeriodicGradients(Options o, View<D> v, int active) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const int width = D + 1 + o.scalars + o.reconVars;
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (face.kind != Boundary::Periodic || face.neighbor <= i) continue;
    const size_t j = face.neighbor;
    const double volume = v.volume[i] + v.volume[j];
    if (face.rotating) {
      double outgoing[(D + 6) * D], incoming[(D + 6) * D];
      auto* left = v.grad + i * width * D;
      auto* right = v.grad + j * width * D;
      rotateGradients<D>(active, face.rotation, left, outgoing);
      rotateGradients<D>(active, face.donorRotation, right, incoming);
      for (int k = 0; k < active * D; ++k) {
        left[k] = (left[k] * v.volume[i] + incoming[k] * v.volume[j]) / volume;
        right[k] = (right[k] * v.volume[j] + outgoing[k] * v.volume[i]) / volume;
      }
      continue;
    }
    for (int k = 0; k < active; ++k) {
      for (int d = 0; d < D; ++d) {
        const size_t li = (i * width + k) * D + d, lj = (j * width + k) * D + d;
        const double sum = v.volume[i] * v.grad[li] + v.volume[j] * v.grad[lj];
        v.grad[li] = v.grad[lj] = sum / volume;
      }
    }
  }
}

/*--- Match PERIODIC_RESIDUAL for the segregated turbulence system. The
 * passive row participates only through its diagonal and residual before
 * being removed from an implicit solve. ---*/
template <int K, int D>
__global__ void completePeriodicTurbulence(Options o, View<D> v) {
  constexpr int B = K * K;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (face.kind != Boundary::Periodic || face.neighbor <= i) continue;
    const size_t active = face.passive ? face.neighbor : i;
    const size_t passive = face.passive ? i : face.neighbor;
    for (int k = 0; k < K; ++k) {
      v.scalarRes[active * K + k] += v.scalarRes[passive * K + k];
      v.scalarRes[passive * K + k] = o.steps ? 0 : v.scalarRes[active * K + k];
    }
    if (o.steps) {
      for (int b = 0; b < B; ++b) {
        v.diagonal[active * B + b] += v.diagonal[passive * B + b];
        v.diagonal[passive * B + b] = b % (K + 1) == 0;
      }
    }
  }
}

template <int K, int D>
__global__ void preparePeriodicTurbulence(Options o, View<D> v) {
  constexpr int B = K * K;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points || !o.steps) return;
  double volume = v.volume[i];
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (face.kind == Boundary::Periodic) volume += v.volume[face.neighbor];
  }
  double* block = v.diagonal + i * B;
  for (int k = 0; k < K; ++k) block[k * K + k] += volume / turbDt(o, v, i);
  double work[B];
  for (int b = 0; b < B; ++b) work[b] = block[b];
  invert<K>(work, v.inverse + i * B, v.report);
}

template <int K, int D>
__global__ void copyPeriodicTurbulence(Options o, View<D> v) {
  const size_t a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= o.faces || !v.faces[a].passive || v.faces[a].node >= o.points) return;
  const auto& face = v.faces[a];
  for (int k = 0; k < K; ++k)
    v.scalar[face.node * K + k] = v.scalar[face.neighbor * K + k];
  if constexpr (K == 1) v.eddy[face.node] = v.eddy[face.neighbor];
}
