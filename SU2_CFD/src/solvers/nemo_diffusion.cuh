/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

struct DiffusionFace {
  double y[maxSpecies], yl[maxSpecies], yr[maxSpecies], ev[maxSpecies], cv[maxSpecies], h[maxSpecies];
  double vel[3], n[3], area, distance, theta;
  Transport z;
};

// Frozen transport Jacobian of CNEMONumerics::ComputeViscousJacs_impl. Each
// invocation assembles one side directly into its conservative edge block.
__device__ __noinline__ void SubtractDiffusionJac(const Gas& gas, int dim, bool left, const DiffusionFace& a,
    const double* vl, const double* vr, const double* dt, const double* dv, const double* flux, double* block) {
  const int ns = gas.ns, en = ns + dim, nv = en + 2;
  const double rl = vl[nv + 1], rr = vr[nv + 1], rho = left ? rl : rr;
  const double ratio = left ? rr / rl : rl / rr, sign = left ? -1. : 1.;
  const auto* v = left ? vl : vr;
  const auto* ds = a.z.diff;
  const double theta = a.theta, dij = a.distance;
  double sumL = 0., sumR = 0., sum = 0.;
  for (int s = 0; s < ns; ++s) {
    sumL += ds[s] * theta / dij * a.yl[s];
    sumR += ds[s] * theta / dij * a.yr[s];
    sum += ds[s] * theta / dij * (a.yr[s] - a.yl[s]);
  }
  // Primitive columns are rho_s, velocity, T and Tve.
  double jac[maxVar][maxVar]{};
  for (int i = 0; i < ns; ++i) {
    const double yl = a.yl[i], yr = a.yr[i];
    const double first = left ? yr + yl * ratio : yr * ratio + yl;
    const double second = left ? -ratio * yl + yr : yl - ratio * yr;
    for (int j = 0; j < ns; ++j) {
      double val = sign * 0.5 * (ds[i] * theta / dij * first);
      val += 0.25 * second * sum + sign * 0.25 * (yl + yr) * (rl + rr) * ds[j] * theta / (dij * rho)
             - sign * 0.25 * (yl + yr) * (rl + rr) * (left ? sumL : sumR) / rho;
      if (j == i) {
        val -= sign * 0.5 * ds[i] * theta / dij * (1 + ratio);
        val += 0.25 * (1. + ratio) * sum;
      }
      jac[i][j] = -val * a.area;
      jac[en][j] -= val * a.h[i] * a.area;
      jac[en + 1][j] -= val * a.ev[i] * a.area;
    }
  }
  for (int i = 0; i < dim; ++i) {
    double work = 0.;
    for (int j = 0; j < dim; ++j) {
      const double t = (i == j ? theta : 0.) + a.n[i] * a.n[j] / 3.;
      jac[ns + i][ns + j] = sign * a.z.mu * t / dij * a.area;
      work += t * a.vel[j];
    }
    jac[en][ns + i] = sign * a.z.mu / dij * work * a.area + 0.5 * flux[ns + i];
  }
  jac[en][en] = sign * a.z.ktr * theta / dij * a.area;
  jac[en][en + 1] = jac[en + 1][en + 1] = sign * a.z.kve * theta / dij * a.area;
  for (int i = 0; i < ns; ++i) {
    jac[en][en] += 0.5 * flux[i] * (gas.ru / gas.species[i].mass + gas.species[i].cvTR);
    jac[en][en + 1] += 0.5 * flux[i] * a.cv[i];
    jac[en + 1][en + 1] += 0.5 * flux[i] * a.cv[i];
  }
  for (int i = 0; i < nv; ++i)
    for (int j = 0; j < nv; ++j) {
      double q = j < ns ? jac[i][j] : 0.;
      for (int k = ns; k < en; ++k) q += jac[i][k] * (j < ns ? -v[k + 2] / rho : j == k ? 1. / rho : 0.);
      q += jac[i][en] * dt[j];
      q += jac[i][en + 1] * dv[j];
      block[i * nv + j] -= q;
    }
}

__device__ __noinline__ void DiffusionFlux(const Gas& gas, int dim, int heavy, bool massFractionGradient,
    const double* normal, const double* dx, double dist2, const double* l, const double* r, const double* el, const double* er,
    const Transport& zl, const Transport& zr, const double* gl, const double* gr, DiffusionFace& a, double* flux) {
  const int ns = gas.ns, en = ns + dim, nv = en + 2;
  const double rl = l[nv + 1], rr = r[nv + 1], rho = 0.5 * (rl + rr);
  auto& z = a.z;
  a.distance = sqrt(dist2);
  double area2 = 0.;
  for (int d = 0; d < dim; ++d) area2 += normal[d] * normal[d];
  a.area = sqrt(area2);
  a.theta = 0.;
  for (int d = 0; d < dim; ++d) {
    a.n[d] = normal[d] / a.area;
    a.theta += a.n[d] * a.n[d];
    a.vel[d] = 0.5 * (l[ns + 2 + d] + r[ns + 2 + d]);
  }
  z.mu = 0.5 * (zl.mu + zr.mu);
  z.ktr = 0.5 * (zl.ktr + zr.ktr);
  z.kve = 0.5 * (zl.kve + zr.kve);
  for (int s = 0; s < ns; ++s) {
    z.diff[s] = 0.5 * (zl.diff[s] + zr.diff[s]);
    a.yl[s] = l[s] / rl;
    a.yr[s] = r[s] / rr;
    a.y[s] = 0.5 * (a.yl[s] + a.yr[s]);
    a.ev[s] = 0.5 * (el[s] + er[s]);
    const auto& sp = gas.species[s];
    a.cv[s] = 0.5 * (VibElectronic(gas, sp, l[ns + 1]).cv + VibElectronic(gas, sp, r[ns + 1]).cv);
#ifdef SU2_CUDA_MPP
    // SU2's face numerics owns a separate Mutation++ instance. The library
    // reads its stored state, not the temperature arguments in the wrapper.
    if (gas.mutation && gas.mutation->referenceEnthalpy)
      a.h[s] = gas.mutation->diffusionH[s];
    else
#endif
      a.h[s] = SpeciesH(gas, s, 0.5 * (l[ns] + r[ns]), a.ev[s]);
  }
  double grad[maxVar][3];
  for (int i = 0; i < nv; ++i) {
    double dot = 0.;
    for (int d = 0; d < dim; ++d) {
      double vl = gl[i * dim + d], vr = gr ? gr[i * dim + d] : 0.;
      if (i < ns && !massFractionGradient) {
        vl = 1. / rl * (vl - a.yl[i] * gl[(nv + 1) * dim + d]);
        if (gr) vr = 1. / rr * (vr - a.yr[i] * gr[(nv + 1) * dim + d]);
      }
      grad[i][d] = 0.5 * (vl + vr);
      if (dx) dot += grad[i][d] * dx[d];
    }
    if (dx) {
      const double diff = i < ns ? a.yr[i] - a.yl[i] : r[i] - l[i];
      for (int d = 0; d < dim; ++d) grad[i][d] -= (dot - diff) * dx[d] / dist2;
    }
  }
  double div = 0.;
  for (int d = 0; d < dim; ++d) div += grad[ns + 2 + d][d];
  for (int j = 0; j < nv; ++j) flux[j] = 0.;
  for (int d = 0; d < dim; ++d) {
    double total = 0., energy = 0., vib = 0.;
    for (int s = 0; s < heavy; ++s) total += rho * z.diff[s] * grad[s][d];
    for (int j = 0; j < dim; ++j) {
      const double tau = z.mu * (grad[ns + 2 + d][j] + grad[ns + 2 + j][d] - (d == j ? 2. / 3. * div : 0.));
      flux[ns + j] += tau * normal[d];
      energy += tau * a.vel[j];
    }
    for (int s = 0; s < heavy; ++s) {
      const double q = rho * z.diff[s] * grad[s][d] - a.y[s] * total;
      flux[s] += q * normal[d];
      energy += q * a.h[s];
      vib += q * a.ev[s];
    }
    energy += z.ktr * grad[ns][d] + z.kve * grad[ns + 1][d];
    vib += z.kve * grad[ns + 1][d];
    flux[en] += energy * normal[d];
    flux[en + 1] += vib * normal[d];
  }
}
