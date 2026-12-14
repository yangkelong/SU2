/*!
 * \file su2_reconstruction.cuh
 * \brief Primitive U-MUSCL reconstruction for the resident compressible solver.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

__device__ inline double venkat(double proj, double delta, double eps) {
  const double y = delta * (delta + proj) + eps;
  return (y + delta * proj) / (y + 2 * proj * proj);
}

/*--- Both extrema include the central node. Flow limiters are retained
 * until the turbulence fluxes have consumed them in the same sweep. ---*/
template <int D, bool Turb>
__global__ void limitSlopes(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const int width = D + 1 + o.scalars + o.muscl;
  const double kappa = Turb ? o.turbKappa : o.musclKappa;
  for (int row = 0; row < width; ++row) {
    const bool scalar = row > D && row <= D + o.scalars;
    if (scalar != Turb) continue;
    const double center = property(o, v, i, row);
    const auto* g = v.grad + (i * width + row) * D;
    double lo = 0, hi = 0, pmin = 0, pmax = 0;
    for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
      const int idx = v.incident[a];
      const auto& edge = v.edges[abs(idx) - 1];
      const size_t j = idx > 0 ? edge.right : edge.left;
      double grad = 0;
      for (int d = 0; d < D; ++d) grad += g[d] * (v.coord[j * D + d] - v.coord[i * D + d]);
      const double delta = property(o, v, j, row) - center;
      const double proj = 0.5 * ((1 - kappa) * grad + kappa * delta);
      lo = fmin(lo, delta);
      hi = fmax(hi, delta);
      pmin = fmin(pmin, proj);
      pmax = fmax(pmax, proj);
    }
    v.limiter[i * width + row] = fmin(venkat(pmin, lo, o.limiterEps), venkat(pmax, hi, o.limiterEps));
  }
}

/*--- Orient the edge out of each endpoint. The Van Albada multiplier is
 * invariant under reversal of both the jump and the projection. ---*/
template <int D>
__device__ double faceValue(Options o, View<D> v, size_t i, size_t j, int row, double kappa, bool limit) {
  const int width = D + 1 + o.scalars + o.muscl;
  const auto* g = v.grad + (i * width + row) * D;
  double proj = 0;
  for (int d = 0; d < D; ++d) proj += g[d] * (v.coord[j * D + d] - v.coord[i * D + d]);
  const double val = property(o, v, i, row), jump = property(o, v, j, row) - val;
  proj = (1 - kappa) * proj + kappa * jump;
  if (limit) {
    const double scale = jump * jump + 1e-6;
    proj *= (scale + proj * jump) / (proj * proj + scale);
  }
  const bool scalar = row > D && row <= D + o.scalars;
  if (scalar ? o.venkatTurb : o.venkat) proj *= v.limiter[i * width + row];
  return val + 0.5 * proj;
}

template <int D>
__device__ State<D> extrapolate(Options o, View<D> v, size_t i, size_t j) {
  const auto& base = v.state[i];
  State<D> s = base;
  const int width = D + 2 + o.scalars;
  for (int k = 0; k < D + 2; ++k) {
    const int row = k == D + 1 ? width - 1 : k;
    const double val = property(o, v, i, row);
    const double next = faceValue(o, v, i, j, row, o.musclKappa, o.vanAlbada);
    if (k < D) {
      s.vel[k] = next;
      s.h += 0.5 * (next * next - val * val);
    } else if (k == D) {
      s.h += o.gas * o.gamma / (o.gamma - 1) * (next - val);
      s.rho = 1 / (o.gas * next);
    } else {
      s.p = next;
      s.rho *= s.p;
    }
  }
  return s;
}

template <int D>
__device__ bool reconstruct(Options o, View<D> v, size_t e, State<D>& l, State<D>& r) {
  const auto& edge = v.edges[e];
  const auto a = extrapolate(o, v, edge.left, edge.right);
  const auto b = extrapolate(o, v, edge.right, edge.left);
  const double ratio = sqrt(fabs(b.rho / a.rho));
  double speed2 = 0;
  for (int d = 0; d < D; ++d) {
    const double u = a.vel[d] + ratio * b.vel[d];
    speed2 += u * u;
  }
  /*--- Match CFlowVariable::UpdateNonPhysicalEdgeCounter. ---*/
  auto& hold = v.firstOrder[e];
  if (!(a.p > 0 && b.p > 0 && a.rho > 0 && b.rho > 0 &&
        (a.h + ratio * b.h) * (1 + ratio) > 0.5 * speed2)) hold = 21;
  if (hold && --hold) return false;
  l = a;
  r = b;
  return true;
}
