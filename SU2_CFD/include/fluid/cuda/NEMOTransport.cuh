/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include "NEMOThermochemistry.cuh"

namespace su2gpu::nemo {

// Collision integrals use SI throughout except the native Debye expression (CGS).
__device__ inline double Collision(const Gas& g, const double* rho, int i, int j, double t, bool first) {
  const auto& tr = g.transport;
  const auto* poly = first ? tr.omega11[i][j] : tr.omega22[i][j];
  if (g.electrons && fabs(tr.omega11[i][j][0]) == 1.) {
    const double kb = tr.kB * 1.e7, ne = g.avogadro * rho[0] / g.species[0].mass * 1.e-6;
    const double charge2 = tr.electronCgs * tr.electronCgs;
    const double length = sqrt(kb * t / 4 / g.pi / ne / charge2);
    const double star = length / (charge2 / (kb * t));
    const auto* p = tr.coulomb[(first ? 0 : 2) + (poly[0] != 1.)];
    return 1.e-20 * 5.e15 * g.pi * ((length / t) * (length / t)) *
           log(p[0] * star * (1 - p[1] * exp(-p[2] * star)) + 1.);
  }
  const double lt = log(t);
  return 1.e-20 * poly[3] * pow(t, poly[0] * lt * lt + poly[1] * lt + poly[2]);
}

__device__ inline double Delta(const Gas& g, const double* rho, int i, int j, double mi, double mj, double t,
                               bool first) {
  const double omega = Collision(g, rho, i, j, t, first);
  const double prefactor = first ? 8. / 3. : 16. / 5.;
  return fmin(1.e16, prefactor * sqrt((2 * mi * mj) / (g.pi * g.ru * t * (mi + mj))) * omega);
}

__device__ inline void GuptaYos(const Gas& g, const double* v, int p, Transport& z) {
  const auto& tr = g.transport;
  const int ns = g.ns;
  const double t = v[ns], tv = v[ns + 1], rho = v[p + 1], kb = tr.kB;
  constexpr double eps = 1.e-16;
  double total = 0., gasR = 0.;
  for (int s = 0; s < ns; ++s) {
    total += v[s] / (rho * g.species[s].mass);
    gasR += g.ru / g.species[s].mass * v[s] / rho;
  }
  const double cv = v[p + 5] / rho;
  for (int i = 0; i < ns; ++i) {
    const bool electron = i < g.electrons;
    const double mi = g.species[i].mass + eps, gi = v[i] / (rho * mi);
    const double temp = electron ? tv : t;
    double diff = 0., visc = 0., trans = 0., rot = 0., elec = 0.;
    for (int j = 0; j < ns; ++j) {
      const double mj = g.species[j].mass + eps, gj = v[j] / (rho * mj);
      const double d1 = Delta(g, v, i, j, mi, mj, temp, true);
      const double d2 = Delta(g, v, i, j, mi, mj, temp, false);
      if (i != j) diff += gj / (kb * temp / (v[p] * d1));
      visc += gj * d2;
      const double ratio = (mi / g.avogadro) / (mj / g.avogadro);
      const double a = 1. + (1. - ratio) * (0.45 - 2.54 * ratio) / ((1. + ratio) * (1. + ratio));
      const bool otherElectron = j < g.electrons;
      const double cr = otherElectron && !electron ? Delta(g, v, i, j, mi, mj, tv, true) : d1;
      const double ct = otherElectron && !electron ? Delta(g, v, i, j, mi, mj, tv, false) : d2;
      // ThermalConductivitiesGY uses rho_i/M_j, unlike DiffusionCoeffGY.
      const double gamma = v[i] / (rho * mj);
      trans += (otherElectron ? 3.54 : a) * gamma * ct;
      rot += gamma * cr;
      elec += gamma * ct;
    }
    z.diff[i] = diff == 0. ? 0. : total * total * mi * (1 - mi * gi) / diff;
    z.mu += (mi / g.avogadro * gi) / visc;
    if (trans <= 0) trans = eps;
    if (rot <= 0) rot = eps;
    if (elec <= 0) elec = eps;
    if (!electron) z.ktr += (15. / 4.) * kb * gi / trans;
    if (tr.rotation[i] != 0.) {
      z.ktr += kb * gi / rot;
      if (!electron) z.kve += kb * cv / gasR * gi / rot;
    }
    if (electron) z.kve += (15. / 4.) * kb * gi / (1.45 * elec);
  }
}

__device__ inline void Wilke(const Gas& g, const double* v, int p, Transport& z) {
  const auto& tr = g.transport;
  const int ns = g.ns;
  const double t = v[ns], tv = v[ns + 1], rho = v[p + 1];
  double x[maxSpecies], mu[maxSpecies], total = 0., mass = 0.;
  for (int s = 0; s < ns; ++s) {
    x[s] = v[s] / g.species[s].mass;
    total += x[s];
  }
  for (int s = 0; s < ns; ++s) {
    x[s] /= total;
    mass += g.species[s].mass * x[s];
  }
  mass *= 1.e-3;
  for (int i = 0; i < ns; ++i) {
    double denom = 0.;
    for (int j = 0; j < ns; ++j) {
      if (i == j || x[j] == 0.) continue;
      const int a = i < j ? i : j, b = i < j ? j : i;
      const double mi = g.species[a].mass * 1.e-3, mj = g.species[b].mass * 1.e-3;
      const double omega = Collision(g, v, a, b, a < g.electrons ? tv : t, true) / g.pi;
      const double dij = 7.1613e-25 * mass * sqrt(t * (1 / mi + 1 / mj)) / (rho * omega);
      denom += x[j] / dij;
    }
    // A pure gas has zero species diffusion, including a one-component limit.
    z.diff[i] = denom == 0. ? 0. : (1. - x[i]) / denom;
    const auto* c = tr.blottner[i];
    mu[i] = 0.1 * exp((c[0] * log(t) + c[1]) * log(t) + c[2]);
  }
  if (tr.method == TransportTable::Method::Sutherland) {
    const double r = t / tr.tRef;
    z.mu = tr.muRef * r * sqrt(r) * ((tr.tRef + tr.sm) / (t + tr.sm));
    z.ktr = tr.kRef * r * sqrt(r) * ((tr.tRef + tr.sk) / (t + tr.sk));
    z.kve = (v[p + 5] / rho) / (v[p + 4] / rho) * z.ktr;
    return;
  }
  for (int i = 0; i < ns; ++i) {
    double phi = 0.;
    const double mi = g.species[i].mass;
    for (int j = 0; j < ns; ++j) {
      const double mj = g.species[j].mass;
      const double c = 1. + sqrt(mu[i] / mu[j]) * pow(mj / mi, 0.25);
      phi += x[j] * c * c / sqrt(8. * (1. + mi / mj));
    }
    const double k = mu[i] * (15. / 4. + tr.rotation[i] / 2.) * g.ru / mi;
    const double kv = mu[i] * VibElectronic(g, g.species[i], tv).cv;
    z.mu += x[i] * mu[i] / phi;
    z.ktr += x[i] * k / phi;
    z.kve += x[i] * kv / phi;
  }
}

__device__ inline Transport TransportProperties(const Gas& gas, const double* v, int dim) {
  Transport z{};
#ifdef SU2_CUDA_MPP
  if (gas.mutation) return rrho::Properties(gas, v);
#endif
  const int p = gas.ns + dim + 2;
  if (gas.transport.method == TransportTable::Method::GuptaYos)
    GuptaYos(gas, v, p, z);
  else
    Wilke(gas, v, p, z);
  return z;
}

}  // namespace su2gpu::nemo
