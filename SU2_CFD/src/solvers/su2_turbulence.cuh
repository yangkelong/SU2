/*!
 * \file su2_turbulence.cuh
 * \brief Device-resident SA and SST transport, sources and implicit systems.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

// CTurbSolver::Impose_Fixed_Values acts only on owned SOLVE points. The
// normal scalar halo exchange distributes the resulting values to ghosts.
template <int D>
__device__ inline bool fixedTurbulence(const Options& o, const View<D>& v, size_t i) {
  if (!o.fixedTurb) return false;
  double projection = 0.;
  for (int d = 0; d < D; ++d) projection += v.coord[i * D + d] * o.fixedTurbDirection[d];
  return projection < o.fixedTurbThreshold;
}

/*--- SetDualTime_Solver resets local CFL to the flow CFL at each physical
 * step boundary, including the turbulence system. ---*/
template <int D>
__device__ double turbDt(Options o, View<D> v, size_t i) {
  const bool reset = o.dualOrder && *v.afterFirst && (!o.adaptive || v.adapt->decision.iteration == 0);
  return (reset ? 1.0 : o.scalarCfl) * v.dt[i];
}

/*--- Original SA without ft2, smooth walls, standard modified vorticity. ---*/
__device__ inline double fv1(double chi) {
  const double cube = chi * chi * chi;
  return cube / (cube + 7.1 * 7.1 * 7.1);
}

template <int D>
__device__ double saSource(Options o, View<D> v, size_t i, double& derivative) {
  const double distance = v.distance[i];
  if (distance <= 1e-10) return 0;
  const double mu = laminarViscosity(o, v.state[i]);
  const double nu = v.scalar[i], chi = nu * v.state[i].rho / mu;
  const double* grad = v.grad + i * (D + 2 + o.reconVars) * D;
  double omega2 = 0;
  for (int d = 0; d < D; ++d) {
    for (int k = 0; k < d; ++k) {
      const double w = grad[k * D + d] - grad[d * D + k];
      omega2 += w * w;
    }
  }
  constexpr double k2 = 0.41 * 0.41, cb1 = 0.1355, cb2 = 0.622, cw1 = cb1 / k2 + (1 + cb2) * 1.5;
  const double omega = sqrt(omega2), ratio = nu / (k2 * distance * distance);
  const double s = ratio * (1 - chi / (1 + chi * fv1(chi)));
  const double shat = fmax(1e-10, omega + (s >= -0.7 * omega ? s :
                           omega * (0.49 * omega + 0.9 * s) / (-0.5 * omega - s)));
  const double r = fmin(10.0, ratio / shat), g = r + 0.3 * (pow(r, 6) - r);
  const double fw = g * pow(65.0 / (pow(g, 6) + 64.0), 1.0 / 6.0);
  if (o.steps) {
    const double invNu = v.state[i].rho / mu, f1 = fv1(chi);
    const double df1 = 3 * chi * chi * invNu * (1 - f1) / (chi * chi * chi + 7.1 * 7.1 * 7.1);
    const double df2 = (chi * chi * df1 - invNu) / pow(1 + chi * f1, 2);
    double ds = (1 - chi / (1 + chi * f1) + nu * df2) / (k2 * distance * distance);
    if (s < -0.7 * omega) {
      const double den = -0.5 * omega - s;
      ds *= (0.9 * omega + omega * (0.49 * omega + 0.9 * s) / den) / den;
    }
    if (shat <= 1e-10) ds = 0;
    const double dr = r >= 10 ? 0 : (shat - nu * ds) / (shat * shat * k2 * distance * distance);
    const double dg = dr * (0.7 + 1.8 * pow(r, 5));
    const double dfw = dg * pow(65.0 / (pow(g, 6) + 64), 1.0 / 6.0) * 64 / (pow(g, 6) + 64);
    derivative = cb1 * (shat + nu * ds) - cw1 * nu * (2 * fw + nu * dfw) / (distance * distance);
  }
  return cb1 * shat * nu - cw1 * fw * nu * nu / (distance * distance);
}

template <int D>
__device__ double shearSquared(Options o, View<D> v, size_t i, bool strain) {
  const auto* g = v.grad + i * (D + 3 + o.reconVars) * D;
  double sum = 0;
  for (int d = 0; d < D; ++d) {
    if (strain) sum += 2 * g[d * D + d] * g[d * D + d];
    for (int k = 0; k < d; ++k) {
      const double x = g[d * D + k] + (strain ? g[k * D + d] : -g[k * D + d]);
      sum += x * x;
    }
  }
  return sum;
}

/*--- CTurbSSTVariable::SetBlendingFunc and CTurbSSTSolver::Postprocessing.
 * Use the updated k and omega gradients. The next sweep reads F1 and mu_t. ---*/
template <int D>
__global__ void blendSST(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const double rho = v.state[i].rho, k = v.scalar[2 * i], w = v.scalar[2 * i + 1];
  const double dist = v.distance[i], eps2 = o.epsilon * o.epsilon;
  const auto* grad = v.grad + (i * (D + 3 + o.reconVars) + D + 1) * D;
  double dot = 0;
  for (int d = 0; d < D; ++d) dot += grad[d] * grad[D + d];
  const double cd = fmax(2 * rho * 0.856 * dot / w, o.sst2003 ? 1e-10 : 1e-20);
  const double a = sqrt(k) / (0.09 * w * dist + eps2);
  const double b = 500 * laminarViscosity(o, v.state[i]) / (rho * dist * dist * w + eps2);
  const double x = fmin(fmax(a, b), 4 * rho * 0.856 * k / (cd * dist * dist + eps2));
  // At an adiabatic wall receiver k can be exactly zero. Match the host
  // near-wall limit on both owned points and stencil ghosts.
  v.blend[i] = v.overset && v.overset[i] == 3 ? 1.0 : tanh(pow(x, 4));
  const double f2 = tanh(pow(fmax(2 * a, b), 2));
  const double shear = fmax(sqrt(shearSquared(o, v, i, o.sst2003)), 1e-12);
  v.eddy[i] = rho * 0.31 * k / fmax(0.31 * w, shear * f2);
}

template <int D>
__device__ void sstSource(Options o, View<D> v, size_t i, double* sum, double* diag) {
  if (v.distance[i] <= 1e-10) return;
  const double rho = v.state[i].rho, k = v.scalar[2 * i], w = v.scalar[2 * i + 1];
  const double f = v.blend[i], vol = v.volume[i];
  const double beta = f * 0.075 + (1 - f) * 0.0828;
  const double alpha = o.sst2003 ? f * (5.0 / 9) + (1 - f) * 0.44 :
                       beta / 0.09 - (0.5 * f + 0.856 * (1 - f)) * 0.41 * 0.41 / 0.3;
  const double strain2 = shearSquared(o, v, i, true);
  const double dk = 0.09 * rho * w * k;
  const double pk = fmin(v.eddy[i] * strain2, (o.sst2003 ? 10 : 20) * dk);
  const double pw = alpha * rho * (o.sst2003 ? pk / v.eddy[i] : strain2);
  sum[0] -= vol * (pk - dk);
  sum[1] -= vol * (pw - beta * rho * w * w);
  diag[0] += vol * 0.09 * w;
  diag[1] += vol * 0.09 * k;
  diag[3] += vol * 2 * beta * w;
}

/*--- Each thread owns a complete row. SA diffusion and SST cross diffusion
 * depend on the row orientation. Reuse the finished flow solve's buffers:
 * two directed 2x2 blocks fit in one 4x4 (2D) or 5x5 (3D) flow block. ---*/
template <int K, int D>
__global__ void assembleTurbulence(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  constexpr int B = K * K;
  if (v.overset && v.overset[i]) {
    freezeOversetRow<K>(v, i, v.scalarRes, o.steps != 0);
    // Turbulence uses directed incident blocks, unlike the shared flow edges.
    if (o.steps)
      for (size_t a = v.row[i]; a < v.row[i + 1]; ++a)
        for (int b = 0; b < B; ++b) v.left[a * B + b] = 0.0;
    return;
  }
  const double ri = v.state[i].rho;
  const auto* yi = v.scalar + i * K;
  double sum[K]{}, diag[B]{};
  for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
    const int idx = v.incident[a];
    const auto& e = v.edges[abs(idx) - 1];
    const size_t j = idx > 0 ? e.right : e.left;
    const double rj = v.state[j].rho;
    const auto* yj = v.scalar + j * K;
    double q = 0, proj = 0, dist2 = 0, normal[D], flux[K]{}, diff[B]{}, off[B]{};
    for (int d = 0; d < D; ++d) {
      normal[d] = idx > 0 ? e.normal[d] : -e.normal[d];
      const double dx = v.coord[j * D + d] - v.coord[i * D + d];
      proj += dx * normal[d];
      dist2 += dx * dx;
      /*--- Scalar upwinding reconstructs velocity only if both MUSCL
       * switches are on. SU2 disables the flow edge limiter here and
       * the ideal-gas Roe gradient table does not include density. ---*/
      double u = v.state[i].vel[d], w = v.state[j].vel[d];
      if (o.musclTurb && o.muscl) {
        u = faceValue(o, v, i, j, d, o.musclKappa, false);
        w = faceValue(o, v, j, i, d, o.musclKappa, false);
      }
      q += 0.5 * (u + w) * normal[d];
    }
    proj /= fmax(dist2, o.epsilon);
    for (int k = 0; k < K; ++k) {
      double g[D];
      corrected(o, v, i, j, D + 1 + k, g);
      for (int d = 0; d < D; ++d) flux[k] += g[d] * normal[d];
      const size_t up = q >= 0 ? i : j, down = q >= 0 ? j : i;
      const double y = o.musclTurb ? faceValue(o, v, up, down, D + 1 + k, o.turbKappa, false)
                                   : v.scalar[up * K + k];
      // The scalar flow reconstruction includes density only for non-SIMD schemes.
      double density = 1.0;
      if constexpr (K == 2)
        density = o.musclTurb && o.reconVars == 3
                    ? faceValue(o, v, up, down, D + 2 + o.scalars, o.musclKappa, false)
                    : v.state[up].rho;
      sum[k] += q * y * density;
      diag[k * K + k] += fmax(q, 0.0);
      off[k * K + k] = fmin(q, 0.0);
    }
    const double mui = laminarViscosity(o, v.state[i]), muj = laminarViscosity(o, v.state[j]);
    const double mu = 0.5 * (mui + muj);
    if constexpr (K == 1) {
      diff[0] = 0.75 * (mui / ri + muj / rj + 1.622 * (yi[0] + yj[0]) - 1.244 * yi[0]);
      /*--- The reducer builds the diagonal from minus the other row's
       * off-diagonal. For nonconservative diffusion the two differ. ---*/
      if (o.turbReducer) diag[0] += 0.75 * 1.244 * (yi[0] - yj[0]) * proj;
      if (o.accurateTurb) {
        diag[0] -= 0.75 * (o.turbReducer ? 1.622 : 0.378) * flux[0];
        off[0] -= 0.75 * 1.622 * flux[0];
      }
    } else {
      const double fi = v.blend[i], fj = v.blend[j];
      const double si = 0.5 * fi + 0.856 * (1 - fi), sj = 0.5 * fj + 0.856 * (1 - fj);
      diff[0] = mu + 0.5 * ((1 - 0.15 * fi) * v.eddy[i] + (1 - 0.15 * fj) * v.eddy[j]);
      diff[3] = mu + 0.5 * (si * v.eddy[i] + sj * v.eddy[j]);
      const double lambda = (1 - fi) * ri * si + (1 - fj) * rj * sj, w = yi[1] + yj[1];
      diff[2] = lambda - 2 * yi[1] * lambda / w;
      if (o.turbReducer) diag[2] += 2 * (yi[1] - yj[1]) * lambda / w * proj / ri;
      if (o.accurateTurb) {
        diag[3] += (o.turbReducer ? -2 : 2) * lambda * yj[1] / (w * w) * flux[0];
        off[3] -= 2 * lambda * yi[1] / (w * w) * flux[0];
      }
    }
    for (int b = 0; b < B; ++b) {
      sum[b / K] -= diff[b] * flux[b % K];
      if (o.steps) {
        diag[b] += diff[b] * proj / (K == 1 ? 1 : ri);
        v.left[size_t(a) * B + b] = off[b] - diff[b] * proj / (K == 1 ? 1 : rj);
      }
    }
  }
  if constexpr (K == 1) {
    double derivative = 0;
    sum[0] -= saSource(o, v, i, derivative) * v.volume[i];
    diag[0] -= derivative * v.volume[i];
  } else {
    sstSource(o, v, i, sum, diag);
  }
  if (o.dualOrder) {
    const double scale = v.volume[i] / o.physicalDt;
    for (int k = 0; k < K; ++k) {
      const size_t a = i * K + k;
      const double now = yi[k] * (K == 1 ? 1 : ri);
      const double prev = v.prevTurb[a] * (K == 1 ? 1 : v.prev[i * (D + 2)]);
      if (o.dualOrder == 1) {
        sum[k] += scale * (now - prev);
      } else {
        const double older = v.olderTurb[a] * (K == 1 ? 1 : v.older[i * (D + 2)]);
        sum[k] += 0.5 * scale * (3 * now - 4 * prev + older);
      }
      diag[k * K + k] += scale * (o.dualOrder == 1 ? 1 : 1.5);
    }
  }
  bool wall = false;
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (face.kind == Boundary::Periodic || face.kind == Boundary::Slip || face.kind == Boundary::Overset) continue;
    if (face.kind == Boundary::HeatTransfer) continue;  // No scalar BC in SU2 for this marker.
    if (face.noSlip) {
      wall = true;
      continue;
    }
    const auto& far = v.far[a];
    double q = 0;
    for (int d = 0; d < D; ++d) q -= 0.5 * (v.state[i].vel[d] + far.vel[d]) * face.normal[d];
    for (int k = 0; k < K; ++k) {
      double ghost = (face.kind == Boundary::Outlet || face.kind == Boundary::SupersonicOutlet) ?
                     yi[k] : o.scalarInf[k];
      if (face.kind == Boundary::Inlet || face.kind == Boundary::SupersonicInlet) {
        const double mu = laminarViscosity(o, far);
        if constexpr (K == 1) {
          ghost = face.turb[0] * mu / far.rho;
        } else {
          double speed2 = 0;
          for (int d = 0; d < D; ++d) speed2 += far.vel[d] * far.vel[d];
          ghost = 1.5 * speed2 * face.turb[0] * face.turb[0];
          if (k) ghost *= far.rho / (mu * face.turb[1]);
        }
      }
      sum[k] += q * (q >= 0 ? yi[k] * (K == 1 ? 1 : ri) : ghost * (K == 1 ? 1 : far.rho));
      diag[k * K + k] += fmax(q, 0.0);
    }
  }
  // Defer the value change until updateTurbulence. Neighboring rows still
  // read the pre-BC state during this kernel.
  const bool strong = wall || fixedTurbulence(o, v, i);
  for (int k = 0; k < K; ++k) v.scalarRes[i * K + k] = strong ? 0 : (o.steps ? -sum[k] : sum[k]);
  if (!o.steps) return;
  if (strong) {
    for (int b = 0; b < B; ++b) diag[b] = (b % (K + 1) == 0);
    for (size_t a = v.row[i]; a < v.row[i + 1]; ++a)
      for (int b = 0; b < B; ++b) v.left[a * B + b] = 0;
  }
  if (!o.periodic) {
    for (int k = 0; k < K; ++k) diag[k * K + k] += v.volume[i] / turbDt(o, v, i);
  }
  for (int b = 0; b < B; ++b) v.diagonal[i * B + b] = diag[b];
  if (!o.periodic) invert<K>(diag, v.inverse + i * B, v.report);
}

template <int K, int D>
__global__ void applyTurbulence(unsigned points, View<D> v, const double* x, double* y, const unsigned* rows = nullptr) {
  const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= points || v.krylov->done) return;
  const size_t i = rows ? rows[row] : row;
  if (v.overset && v.overset[i]) {
    for (int k = 0; k < K; ++k) y[i * K + k] = x[i * K + k];
    return;
  }
  double result[K]{};
  multiplyAdd<K>(v.diagonal + i * K * K, x + i * K, 1.0, result);
  for (size_t a = v.row[i]; a < v.row[i + 1]; ++a) {
    const int idx = v.incident[a];
    const auto& edge = v.edges[abs(idx) - 1];
    const size_t j = idx > 0 ? edge.right : edge.left;
    multiplyAdd<K>(v.left + a * K * K, x + j * K, 1.0, result);
  }
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a)
    if (v.faces[a].passive)
      for (int k = 0; k < K; ++k) result[k] = 0;
  for (int k = 0; k < K; ++k) y[i * K + k] = result[k];
}

template <int K, int D>
__global__ void updateTurbulence(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  const double rho = v.state[i].rho, weight = K == 1 ? 1 : rho;
  double* y = v.scalar + i * K;
  v.flowTurb[i * K] = v.eddy[i];
  if constexpr (K == 2) v.flowTurb[i * K + 1] = y[0];
  const auto kind = v.overset ? v.overset[i] : 0;
  if (kind && kind != 3) return;
  // Match CIntegration: a strong wall condition takes precedence over the
  // fixed inflow half-space. Never overwrite a lagged donor snapshot.
  const bool fixed = !kind && fixedTurbulence(o, v, i);
  if (fixed)
    for (int k = 0; k < K; ++k) y[k] = o.scalarInf[k];
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (!face.noSlip || face.kind == Boundary::HeatTransfer) continue;
    y[0] = 0;
    if constexpr (K == 2) {
      const double h = v.overset && face.oversetSpacing > 0.0 ? face.oversetSpacing : face.spacing;
      y[1] = 60 * laminarViscosity(o, v.state[i]) / (rho * 0.075 * h * h);
    }
  }
  // A constrained SST wall uses the local condition above without the
  // transport update, its k floor, or interpolation from a different wall.
  if (kind) return;
  const double volume = v.fullVolume[i];
  double du[K], relax = 1;
  for (int k = 0; k < K; ++k) {
    const auto b = i * K + k;
    du[k] = fixed ? 0. : (o.steps ? v.increment[b] : -turbDt(o, v, i) / volume * v.scalarRes[b]);
    const double ratio = fabs(du[k] / (weight * y[k] + o.epsilon));
    if (ratio > o.maxTurb) relax = fmin(relax, o.maxTurb / ratio);
  }
  if (relax < 1e-10) relax = 0;
  if (o.adaptive && o.steps) v.relax[i] = fmin(v.relax[i], relax);
  for (int k = 0; k < K; ++k) {
    const double next = (weight * y[k] + relax * du[k]) / weight;
    if (!isfinite(next)) atomicExch(&v.report->failed, 1);
    if constexpr (K == 1) {
      y[k] = fmax(next, o.epsilon);
      v.eddy[i] = rho * y[k] * fv1(y[k] * rho / laminarViscosity(o, v.state[i]));
    } else {
      y[k] = fmin(k ? 1e15 : 1e10, fmax(k ? 1e-4 : 1e-10, next));
    }
  }
}
