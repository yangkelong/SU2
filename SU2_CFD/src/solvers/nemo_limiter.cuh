/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

__device__ inline double Muscl(double projection, double delta, double kappa) {
  const double central = 0.5 * delta;
  return (1 - kappa) * (projection - central) + (1 + kappa) * central;
}

#include "su2_limiter_value.cuh"

// NEMO takes the minimum over all variables at both endpoints.
// Keep per-variable factors only for requested LIMITER output fields.
template <unsigned ns, unsigned dim, class Stencil>
__global__ void Limit(size_t count, const Edge* edges, Stencil mesh, const double* x,
                      const double* prim, const double* gradients, Options opts, const double* ranges,
                      const double* distance, double* limit, double* components, const int* periodic, const double* bounds) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  constexpr unsigned np = ns + 8 + dim;
  double value = 2;
  for (unsigned k = 0; k < np; ++k) {
    double minP = 0, maxP = 0, minD = 0, maxD = 0;
    if (periodic && periodic[i] >= 0) {
      const auto q = 2*(size_t(periodic[i])*np+k);
      minD = bounds[q] - prim[i*np+k];
      maxD = bounds[q+1] - prim[i*np+k];
    }
    for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
      const int id = mesh.neighbors[p];
      const auto& edge = edges[abs(id) - 1];
      const size_t j = id > 0 ? edge.right : edge.left;
      const double delta = prim[j * np + k] - prim[i * np + k];
      double dot = 0;
      for (unsigned d = 0; d < dim; ++d)
        dot += 0.5 * (x[j * dim + d] - x[i * dim + d]) * gradients[(i * np + k) * dim + d];
      const double projection = Muscl(dot, 0.5 * delta, opts.kappa);
      minP = fmin(minP, projection);
      maxP = fmax(maxP, projection);
      minD = fmin(minD, delta);
      maxD = fmax(maxD, delta);
    }
    double eps = opts.eps2;
    if (opts.limiter == Slope::Wang) {
      const double w = opts.limiterCoeff * (ranges[2*k] + ranges[2*k+1]);
      eps = fmax(w*w, DBL_EPSILON);
    }
    auto slope = [&](double projection, double delta) {
      const double phi = limiterValue(opts.limiter, projection, delta, eps);
      if (!opts.regularizeLimiter) return phi;
      return su2nemo::RegularizeSlope(phi, delta, projection, prim[i*np+k], prim[i*np+np-3],
                                      k >= ns + 2 && k < ns + 2 + dim);
    };
    const double phi = fmin(slope(minP, minD), slope(maxP, maxD));
    value = fmin(value, phi);
    if (components) components[i*np+k] = phi;
  }
  if (distance) {
    constexpr double pi = 3.14159265358979323846;
    const double z = opts.distanceScale > 0. ? distance[i]/opts.distanceScale - 1. : (distance[i] > 0. ? 1. : -1.);
    const double factor = z <= -1. ? 0. : z >= 1. ? 1. : 0.5*(1. + z + sin(pi*z)/pi);
    value *= factor;
    if (components)
      for (unsigned k = 0; k < np; ++k) components[i*np+k] *= factor;
  }
  limit[i] = value;
}

template <unsigned ns, unsigned dim, bool positive>
struct Reconstruction {
  static constexpr unsigned np = ns + 8 + dim;
  const double *x, *prim, *gradients, *limit;
  Slope slope;
  double ramp, kappa;
  unsigned char* fallback;

  __device__ double Increment(size_t i, size_t j, unsigned k) const {
    double dot = 0;
    for (unsigned d = 0; d < dim; ++d)
      dot += gradients[(i * np + k) * dim + d] * (x[j * dim + d] - x[i * dim + d]);
    return ramp * Muscl(dot, prim[j * np + k] - prim[i * np + k], kappa);
  }

  __device__ double Factor(size_t i, size_t j) const {
    if (slope == Slope::None) return 1;
    if (slope != Slope::VanAlbada) return fmin(limit[i], limit[j]);
    double value = 2;
    for (unsigned k = 0; k < np; ++k) {
      const double delta = prim[j * np + k] - prim[i * np + k];
      const double l = Increment(i, j, k), r = -Increment(j, i, k);
      value = fmin(value, delta * (l + delta) / (l * l + delta * delta + 1.e-16));
      value = fmin(value, delta * (r + delta) / (r * r + delta * delta + 1.e-16));
    }
    return value;
  }

  __device__ bool Extrapolate(size_t i, size_t j, double factor, double* out,
                              su2nemo::SpeciesFace* status = nullptr, bool applyLimit = false) const {
    bool changed = false;
    for (unsigned k = 0; k < np; ++k) {
      const double v = prim[i * np + k];
      out[k] = v + 0.5 * factor * Increment(i, j, k);
      changed |= out[k] != v;
    }
    if (positive || applyLimit) {
      if (!changed) return false;
      const auto result = su2nemo::LimitSpecies(prim + np * i, out, ns + dim + 3, ns);
      if (status) *status = result;
      changed = false;
      for (unsigned k = 0; k < np; ++k) changed |= out[k] != prim[np * i + k];
    }
    return changed;
  }
};
