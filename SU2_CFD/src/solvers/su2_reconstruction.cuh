/*!
 * \file su2_reconstruction.cuh
 * \brief Primitive U-MUSCL reconstruction for the resident compressible solver.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

// Wang uses the global range of each individual primitive or turbulence variable.
// First reduce owned points into block ranges, then reduce the block ranges.
template <bool Final, int D>
__global__ void limiterRanges(Options o, View<D> v, unsigned count, double* partial) {
  // Multi-device reductions are dispatched outside the graph, before launchStep.
  if (o.devices == 1 && v.pastLimit && *v.pastLimit) return;
  const unsigned t = threadIdx.x, row = blockIdx.y;
  double lo = INFINITY, hi = -INFINITY;
  for (size_t i = blockIdx.x * blockDim.x + t; i < count; i += gridDim.x * blockDim.x) {
    if constexpr (Final) {
      const size_t k = 2 * (row * count + i);
      lo = fmin(lo, partial[k]);
      hi = fmax(hi, partial[k + 1]);
    } else {
      const double value = property(o, v, i, row);
      lo = fmin(lo, value);
      hi = fmax(hi, value);
    }
  }
  __shared__ double minima[threads], maxima[threads];
  minima[t] = lo;
  maxima[t] = hi;
  for (unsigned stride = threads / 2; stride; stride >>= 1) {
    __syncthreads();
    if (t < stride) {
      minima[t] = fmin(minima[t], minima[t + stride]);
      maxima[t] = fmax(maxima[t], maxima[t + stride]);
    }
  }
  if (t == 0) {
    double* pair = (Final ? v.ranges : partial) + 2 * (row * gridDim.x + blockIdx.x);
    pair[0] = minima[0];
    pair[1] = maxima[0];
  }
}

// Mirror CLimiterDetails, including the signed cubic term of Nishikawa R4.
__device__ inline double limiterValue(Limiter::Kind kind, double proj, double delta, double eps) {
  using Kind = Limiter::Kind;
  if (kind == Kind::R3 || kind == Kind::R4 || kind == Kind::R5) {
    const double p = fabs(delta), m = fabs(proj);
    if (p > 2.0 * m) return 1.0;
    double power = p * p, weight = 4.0 * m * m;
    if (kind == Kind::R4) {
      power *= delta;
      weight = 2.0 * m * (p * p - 2.0 * m * (p - 2.0 * m));
    } else if (kind == Kind::R5) {
      power *= power;
      weight *= 2.0 * (p * p - 2.0 * m * (p - m));
    }
    const double y = p * fabs(power) + eps;
    return (y + p * weight) / (y + m * (power + weight));
  }
  const double y = delta * (delta + proj) + eps;
  return (y + delta * proj) / (y + 2.0 * proj * proj);
}

template <int D>
__device__ inline double limiterFactor(Limiter::Kind kind, const Options& o, const View<D>& v, size_t i) {
  if (kind != Limiter::Kind::Sharp && kind != Limiter::Kind::Wall) return 1.0;
  const double distance = kind == Limiter::Kind::Wall ? v.distance[i] : v.sharp[i];
  if (distance <= 0.0 || o.distanceScale <= 0.0) return 0.0;
  const double x = distance / o.distanceScale - 1.0;
  if (x >= 1.0) return 1.0;
  constexpr double pi = 3.14159265358979323846;
  return 0.5 * (1.0 + x + sin(pi * x) / pi);
}

// Use the same ordering as LimiterHelpers::umusclProjection on the CPU.
__device__ inline double musclProjection(double gradient, double jump, double kappa) {
  const double center = 0.5 * jump;
  return (1.0 - kappa) * (gradient - center) + (1.0 + kappa) * center;
}

// Include values on the partner half of the periodic stencil. For rotations
// compare each velocity and each projected increment in the receiver frame.
template <int D, bool Turb>
__device__ void donorExtrema(const Options& o, const View<D>& v, const Face& face, int row, double center,
                             double& lo, double& hi, double& pmin, double& pmax) {
  const int width = D + 1 + o.scalars + o.reconVars;
  const size_t i = face.neighbor;
  const bool vector = face.rotating && row < D;
  auto value = [&](size_t j) {
    if (!vector) return property(o, v, j, row);
    double x = 0;
    for (int k = 0; k < D; ++k) x += face.donorRotation[row * 3 + k] * v.state[j].vel[k];
    return x;
  };
  const double donor = value(i);
  lo = fmin(lo, donor - center);
  hi = fmax(hi, donor - center);
  for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
    const int idx = v.incident[a];
    const size_t j = idx > 0 ? v.edges[idx - 1].right : v.edges[-idx - 1].left;
    const double x = value(j);
    lo = fmin(lo, x - center);
    hi = fmax(hi, x - center);
    if (!face.rotating || Turb) continue;
    double projection = 0;
    for (int d = 0; d < D; ++d) {
      const auto* g = v.recon + i * width * D;
      double slope = 0;
      if (vector) {
        for (int k = 0; k < D; ++k) slope += face.donorRotation[row * 3 + k] * g[k * D + d];
      } else {
        slope = g[row * D + d];
      }
      projection += slope * (v.coord[j * D + d] - v.coord[i * D + d]);
    }
    const double inc = 0.5 * musclProjection(projection, x - donor, o.musclKappa);
    pmin = fmin(pmin, inc);
    pmax = fmax(pmax, inc);
  }
}

template <int D, bool Turb>
__global__ void matchLimiters(Options o, View<D> v, unsigned pair) {
  const size_t a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= o.faces || (v.pastLimit && *v.pastLimit)) return;
  const auto& f = v.faces[a];
  if (f.kind != Boundary::Periodic || f.pair != pair || f.node >= f.neighbor) return;
  const int width = D + 1 + o.scalars + o.reconVars;
  for (int k = 0; k < width; ++k) {
    if ((k > D && k <= D + int(o.scalars)) != Turb || (f.rotating && k < D)) continue;
    auto& l = v.limiter[size_t(f.node) * width + k];
    auto& r = v.limiter[size_t(f.neighbor) * width + k];
    l = r = fmin(l, r);
  }
}

/*--- Both extrema include the central node. Flow limiters are retained
 * until the turbulence fluxes have consumed them in the same sweep. ---*/
template <int D, bool Turb>
__global__ void limitSlopes(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil || (v.pastLimit && *v.pastLimit)) return;
  const auto limiter = Turb ? o.turbLimiter : o.flowLimiter;
  const double factor = limiterFactor(limiter.kind, o, v, i);
  const int width = D + 1 + o.scalars + o.reconVars;
  const double kappa = Turb ? o.turbKappa : o.musclKappa;
  for (int row = 0; row < width; ++row) {
    const bool scalar = row > D && row <= D + o.scalars;
    if (scalar != Turb) continue;
    const double center = property(o, v, i, row);
    const auto* g = v.recon + (i * width + row) * D;
    double lo = 0, hi = 0, pmin = 0, pmax = 0;
    for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
      const int idx = v.incident[a];
      const auto& edge = v.edges[abs(idx) - 1];
      const size_t j = idx > 0 ? edge.right : edge.left;
      double grad = 0;
      for (int d = 0; d < D; ++d) grad += g[d] * (v.coord[j * D + d] - v.coord[i * D + d]);
      const double delta = property(o, v, j, row) - center;
      const double proj = 0.5 * musclProjection(grad, delta, kappa);
      lo = fmin(lo, delta);
      hi = fmax(hi, delta);
      pmin = fmin(pmin, proj);
      pmax = fmax(pmax, proj);
    }
    if (o.periodic && v.periodicNode[i]) {
      for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a)
        if (v.faces[a].kind == Boundary::Periodic)
          donorExtrema<D, Turb>(o, v, v.faces[a], row, center, lo, hi, pmin, pmax);
    }
    double eps = limiter.epsilon;
    if (limiter.kind == Limiter::Kind::Wang) {
      const double scaled = o.venkatCoeff * (v.ranges[2 * row + 1] - v.ranges[2 * row]);
      eps = fmax(eps, scaled * scaled);
    }
    v.limiter[i * width + row] = factor * fmin(limiterValue(limiter.kind, pmin, lo, eps),
                                              limiterValue(limiter.kind, pmax, hi, eps));
  }
}

/*--- Orient the edge out of each endpoint. The Van Albada multiplier is
 * invariant under reversal of both the jump and the projection. ---*/
template <int D>
__device__ double faceValue(Options o, View<D> v, size_t i, size_t j, int row, double kappa, bool limit) {
  const int width = D + 1 + o.scalars + o.reconVars;
  const auto* g = v.recon + (i * width + row) * D;
  double proj = 0;
  for (int d = 0; d < D; ++d) proj += g[d] * (v.coord[j * D + d] - v.coord[i * D + d]);
  const double val = property(o, v, i, row), jump = property(o, v, j, row) - val;
  proj = musclProjection(proj, jump, kappa);
  const bool scalar = row > D && row <= D + o.scalars;
  auto kind = scalar ? o.turbLimiter.kind : o.flowLimiter.kind;
  // After LIMITER_ITER flow uses its frozen point factors. The CPU scalar
  // edge solver switches the transported variable to unlimited reconstruction.
  if (scalar && v.pastLimit && *v.pastLimit) kind = Limiter::Kind::None;
  if (kind == Limiter::Kind::VanAlbada) {
    if (scalar || limit) {
      if (!scalar && o.reconVars == 3) {
        proj *= jump * (proj + jump) / (proj * proj + jump * jump + o.epsilon);
      } else {
        const double scale = jump * jump + 1e-6;
        proj *= (scale + proj * jump) / (proj * proj + scale);
      }
    }
  } else if (kind != Limiter::Kind::None) {
    proj *= v.limiter[i * width + row];
  }
  return val + 0.5 * proj;
}

template <int D>
__device__ State<D> extrapolate(Options o, View<D> v, size_t i, size_t j) {
  const auto& base = v.state[i];
  State<D> s = base;
  if (o.reconVars == 3) {
    const int pressure = D + 1 + o.scalars;
    for (int d = 0; d < D; ++d) s.vel[d] = faceValue(o, v, i, j, d, o.musclKappa, true);
    s.p = faceValue(o, v, i, j, pressure, o.musclKappa, true);
    s.rho = faceValue(o, v, i, j, pressure + 1, o.musclKappa, true);
    s.h = faceValue(o, v, i, j, pressure + 2, o.musclKappa, true);
    return s;
  }
  const int width = D + 2 + o.scalars;
  for (int k = 0; k < D + 2; ++k) {
    const int row = k == D + 1 ? width - 1 : k;
    const double val = property(o, v, i, row);
    const double next = faceValue(o, v, i, j, row, o.musclKappa, true);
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
  auto a = extrapolate(o, v, edge.left, edge.right);
  auto b = extrapolate(o, v, edge.right, edge.left);
  if (o.lowMachCorrection && a.p > 0 && a.rho > 0 && b.p > 0 && b.rho > 0) correctLowMach(o, a, b);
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
