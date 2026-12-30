/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/* Native SU2_NONEQ, FP64. Equations follow CSU2TCLib and CNEMOGas.
 * Stateless table / point separation inspired by MadanBK1/SU2 su2kokkos
 * (e911a677a1, NEMOGasKokkos.hpp). No Kokkos runtime or host gas callbacks. */
#pragma once

#include "NEMOGas.hpp"
#include "../../../../Common/include/physics/NEMOThermo2T.hpp"
#include "../../../../Common/include/physics/NEMOTransfer2T.hpp"
#ifdef SU2_CUDA_MPP
#include "NEMOMutation.cuh"
#endif
#include <cmath>

namespace su2gpu::nemo {

// Keep the raw library energy offset separate from the SU2 reference
// enthalpy used by CNEMOGas::ComputedPdU.
__device__ inline double StaticEnergy(const Gas& gas, int i, double t, double eve) {
  const auto& sp = gas.species[i];
#ifdef SU2_CUDA_MPP
  if (gas.mutation) return sp.cvTR*t + eve + gas.mutation->ru*gas.mutation->shift[i]/sp.mass;
#endif
  const double ef = sp.formation - gas.ru / sp.mass * sp.reference;
  return sp.cvTR * (t - sp.reference) + eve + ef;
}

__device__ inline double SpeciesH(const Gas& gas, int i, double t, double eve) {
  const auto& sp = gas.species[i];
#ifdef SU2_CUDA_MPP
  if (gas.mutation) return StaticEnergy(gas,i,t,eve) + (sp.electron ? eve/1.5 : gas.mutation->ru*t/sp.mass);
#endif
  return gas.ru / sp.mass * t + sp.cvTR * t + sp.formation + eve;
}

struct Modes {
  double energy, cv;
};

__device__ inline double VibrationalEnergy(const Gas& g, const Species& s, double t) {
  return s.thetaV == 0 ? 0 : g.ru / s.mass * s.thetaV / (exp(s.thetaV / t) - 1.0);
}

// Share partition sums between the energy and its derivative in the Tve solve.
__device__ inline Modes VibElectronic(const Gas& g, const Species& s, double t) {
  if (g.thermal.enabled) {
    const auto a = su2::thermal::Properties(g.thermal, s.index, t, t);
    return {a.eve, a.cvve};
  }
#ifdef SU2_CUDA_MPP
  if (g.mutation) {
    const auto z = rrho::Modes(g, s.index, t, rrho::Electronic(g, t));
    const double r = g.mutation->ru / s.mass;
    return {r * (z.ev + z.ee), r * (z.cv + z.ce)};
  }
#endif
  const double R = g.ru / s.mass;
  if (s.electron) {
    const double ef = s.formation - R * s.reference;
    return {1.5 * R * (t - s.reference) + ef, 1.5 * R};
  }
  double e = 0, cv = 0;
  if (s.thetaV != 0) {
    const double x = s.thetaV / t, y = exp(x);
    e = R * s.thetaV / (y - 1);
    cv = R * x * x * y / ((y - 1) * (y - 1));
  }
  double sum = 0, z = 0, dsum = 0, dz = 0;
  for (int l = 0; l < s.levels; ++l) {
    const double theta = s.thetaE[l], x = theta / t, weight = exp(-x);
    const double gl = s.degeneracy[l];
    sum += gl * theta * weight;
    z += gl * weight;
    dsum += gl * (x * x) * weight;
    dz += gl * x / t * weight;
  }
  if (s.levels) {
    e += R * (sum / z);
    cv += R * (dsum / z - sum * dz / (z * z));
  }
  return {e, cv};
}

__device__ inline Modes MixtureModes(const Gas& g, const double* rho, double t) {
  Modes total{};
  for (int s = 0; s < g.ns; ++s) {
    const auto m = VibElectronic(g, g.species[s], t);
    total.energy += rho[s] * m.energy;
    total.cv += rho[s] * m.cv;
  }
  return total;
}

// Same stopping criteria and damped Newton / bisection sequence as SU2.
// Report failure to the caller. Only the native update policy may then use Tve = T.
__device__ inline bool InvertEve(const Gas& g, const double* rho, double target, double& t) {
  constexpr double lo = 50., hi = 80000., tol = 1e-6;
  t = fmin(hi, fmax(lo, t));
  for (int k = 0; k < 100; ++k) {
    const auto m = MixtureModes(g, rho, t);
    if (!(m.cv > 0)) break;
    const double next = t + (target - m.energy) / m.cv * 0.9;
    const bool converged = fabs(next - t) < tol && t > lo && t < hi;
    t = next;
    if (converged) return true;
    if (!(t > 0) || !isfinite(t)) break;
  }
  double a = lo, b = hi;
  for (int k = 0; k < 100; ++k) {
    t = 0.5 * (a + b);
    const double energy = MixtureModes(g, rho, t).energy;
    if (fabs(energy - target) < tol) return true;
    if (energy > target) b = t;
    else a = t;
  }
  return false;
}

// Do not use the native constant-Cv formula or a nonnegative mode-energy
// test here. The thermal table uses a finite-temperature energy reference.
__device__ __noinline__ inline bool ThermalPrimitive(const su2::thermal::Table& db, int dim, const double* u,
                                                    double* v, double* eve) {
  const int en = 5 + dim, p = en + 2;
  double rho = 0., rhoR = 0., speed2 = 0.;
  for (int i = 0; i < 5; ++i) {
    if (!(u[i] >= 0.)) return false;
    v[i] = u[i];
    rho += u[i];
    rhoR += u[i] * db.ru / db.sp[i].mass;
  }
  if (!(rho > 0.)) return false;
  for (int d = 0; d < dim; ++d) {
    v[7 + d] = u[5 + d] / rho;
    speed2 += v[7 + d] * v[7 + d];
  }
  double t = 0., tv = v[6];
  if (!su2::thermal::Invert(db, u, u[en] - 0.5 * rho * speed2, u[en + 1], t, tv)) return false;
  double cv = 0., cvve = 0.;
  for (int i = 0; i < 5; ++i) {
    const auto a = su2::thermal::Properties(db, i, t, tv);
    eve[i] = a.eve;
    cv += u[i] * a.cvtr;
    cvve += u[i] * a.cvve;
  }
  v[5] = t;
  v[6] = tv;
  v[p] = rhoR * t;
  v[p + 1] = rho;
  v[p + 2] = (u[en] + v[p]) / rho;
  v[p + 3] = sqrt((1. + rhoR / cv) * v[p] / rho);
  v[p + 4] = cv;
  v[p + 5] = cvve;
  return true;
}

// Layout matches CNEMOEulerVariable, with the previous Tve as Newton seed.
// U = [rho_s, momentum, rhoE, rhoEve]. V = [rho_s, T, Tve, u, p, rho, h, a, rhoCvtr, rhoCvve].
template <int ND>
__device__ inline bool ConsToPrim(const Gas& g, const double* u, double* v, double* eve, bool* equilibrium = nullptr) {
  if (g.thermal.enabled) return ThermalPrimitive(g.thermal, ND, u, v, eve);
  const int ns = g.ns, en = ns + ND, p = en + 2;
  double rho = 0, cv = 0, ref = 0, formation = 0, mol = 0;
  for (int s = 0; s < ns; ++s) {
    const auto& sp = g.species[s];
    if (!(u[s] >= 0)) return false;
    v[s] = u[s];
    rho += u[s];
    if (sp.electron) {  // Electron translation belongs to the Tve pool.
#ifdef SU2_CUDA_MPP
      if (g.mutation) formation += u[s] * g.mutation->shift[s] * g.mutation->ru / sp.mass;
#endif
      continue;
    }
    cv += u[s] * sp.cvTR;
    mol += u[s] / sp.mass;
#ifdef SU2_CUDA_MPP
    if (g.mutation) {
      formation += u[s] * g.mutation->shift[s] * g.mutation->ru / sp.mass;
      continue;
    }
#endif
    ref += u[s] * sp.cvTR * sp.reference;
    formation += u[s] * (sp.formation - g.ru / sp.mass * sp.reference);
  }
  if (!(rho > 0) || !(cv > 0) || !isfinite(u[en + 1]) || (!equilibrium && u[en + 1] < 0.)) return false;
  double speed2 = 0;
  for (int d = 0; d < ND; ++d) {
    const double vel = u[ns + d] / rho;
    v[ns + 2 + d] = vel;
    speed2 += vel * vel;
  }
  const double t = (u[en] - u[en + 1] - formation + ref - 0.5 * rho * speed2) / cv;
  if (!(t > 50 && t < 80000)) {
    // Native CPU Cons2PrimVar updates Tve even when the translational
    // temperature fails the bounds check. It is the Newton seed when
    // SetPrimVar retries the saved solution at this point.
    if (equilibrium && g.fixedTve <= 0. && isfinite(t)
#ifdef SU2_CUDA_MPP
        && !g.mutation
#endif
    ) {
      double seed = v[ns + 1] < 1 ? t : v[ns + 1];
      v[ns + 1] = InvertEve(g, u, u[en + 1], seed) ? seed : fmin(80000., fmax(50., t));
    }
    return false;
  }
  double tv = v[ns + 1] < 1 ? t : v[ns + 1];
  if (g.fixedTve > 0)
    tv = g.fixedTve;
  else {
#ifdef SU2_CUDA_MPP
    if (g.mutation) {
      if (!rrho::Invert(g, u, rho, u[en]-0.5*rho*speed2, u[en+1], tv)) return false;
    } else
#endif
    if (!InvertEve(g, u, u[en + 1], tv)) {
      if (!equilibrium) return false;
      tv = t;
      *equilibrium = true;
    }
    if (!(tv > 50 && tv < 80000)) return false;
  }
  v[ns] = t;
  v[ns + 1] = tv;
  double pressure = 0, cvve = 0;
  for (int s = 0; s < ns; ++s) {
    pressure += u[s] * g.ru / g.species[s].mass * (g.species[s].electron ? tv : t);
    const auto m = VibElectronic(g, g.species[s], tv);
    eve[s] = m.energy;
    cvve += u[s] * m.cv;
  }
  v[p] = pressure;
  v[p + 1] = rho;
  v[p + 2] = (u[en] + pressure) / rho;
  v[p + 3] = sqrt((1.0 + g.ru / cv * mol) * pressure / rho);
  v[p + 4] = cv;
#ifdef SU2_CUDA_MPP
  // CNEMOGas::ComputerhoCvtr stores the prefix [0,nHeavy). This differs
  // from the heavy-particle sum [nEl,ns) used in T and the sound speed
  // by Mutation++ when the electron is first. Match both CPU quantities
  // without subtracting two nearly equal positive numbers.
  if (g.mutation && g.electrons) {
    double stored = 0.;
    for (int i = 0; i < ns-g.electrons; ++i) stored += u[i]*g.species[i].cvTR;
    v[p+4] = stored;
  }
#endif
  v[p + 5] = cvve;
  return isfinite(pressure) && isfinite(cvve);
}

// Many native reactions depend on T alone. Avoid two general FP64
// powers for unit/zero exponents in both the rate and its Jacobian.
__device__ inline double ReactionTemperatureProduct(double t, double tv, double a, double b) {
  if (a == 1. && b == 0.) return t;
  if (a == 0. && b == 1.) return tv;
  return pow(t, a) * pow(tv, b);
}

__device__ inline double RateTemperature(double t, double tv, double a, double b) {
  const double x = ReactionTemperatureProduct(t, tv, a, b);
  return 0.5 * (x + 800.0 + sqrt((x - 800.0) * (x - 800.0) + 80.0 * 80.0));
}

__device__ inline double Arrhenius(const Reaction& r, double t) {
  return r.coefficient * exp(r.eta * log(t)) * exp(-r.theta / t);
}

// N is in molecules/cm^3. Match CSU2TCLib::ComputeKeqConstants, including its
// unsigned table index below 1e14. No extrapolation outside rows [0,5].
// Number density is shared by every reaction at this point. Compute
// its table interval once, keeping the interpolation order unchanged.
struct EquilibriumInterval {
  unsigned row;
  double n, low = 1.;
  __device__ explicit EquilibriumInterval(double density) : n(density) {
    const int exponent = static_cast<int>(floor(log10(n)));
    row = static_cast<unsigned>(exponent - 14);
    if (row > 0 && row < 5)
      for (int j = 0; j < exponent; ++j) low *= 10.;
  }
};

__device__ inline double Equilibrium(const Reaction& r, EquilibriumInterval interval, double t, double* dlog = nullptr) {
  const unsigned row = interval.row;
  double a[5];
  if (row == 0 || row >= 5) {
    for (int i = 0; i < 5; ++i) a[i] = r.equilibrium[row == 0 ? 0 : 5][i];
  } else {
    const double low = interval.low, n = interval.n;
    for (int i = 0; i < 5; ++i) {
      const double left = r.equilibrium[row][i];
      a[i] = (r.equilibrium[row + 1][i] - left) / (10 * low - low) * (n - low) + left;
    }
  }
  const double z = 1.e4 / t;
  if (dlog) *dlog = (a[0] * t / 1.e4 - a[2] - a[3] * z - 2 * a[4] * z * z) / t;
  return exp(a[0] * (t / 1.e4) + a[1] + a[2] * log(z) + a[3] * z + a[4] * z * z);
}

// ws [kg/(m^3 s)] is reused by the chemistry-vibration coupling. Total energy
// already includes formation energy and receives no volumetric heat release.
__device__ inline void ProductionRates(const Gas& g, const double* v, double number, double* ws) {
  const int ns = g.ns;
  if (g.kinetics.enabled) {
    double mass[5];
    for (int i = 0; i < 5; ++i) mass[i] = g.species[i].mass;
    su2::kinetics::Evaluate(g.kinetics, mass, v, v[5], v[6], ws);
    return;
  }
  const EquilibriumInterval interval(number * 1.e-6);
  for (int k = 0; k < g.nr; ++k) {
    const auto& r = g.reactions[k];
    const double tf = RateTemperature(v[ns], v[ns + 1], r.af, r.bf);
    const double tb = RateTemperature(v[ns], v[ns + 1], r.ab, r.bb);
    const double kf = Arrhenius(r, tf);
    const double kb = Arrhenius(r, tb) / Equilibrium(r, interval, tb);
    double f = 1, b = 1;
    for (int i = 0; i < 3; ++i) {
      const int l = r.reactant[i], h = r.product[i];
      if (l != ns) f *= 0.001 * v[l] / g.species[l].mass;
      if (h != ns) b *= 0.001 * v[h] / g.species[h].mass;
    }
    const double rate = 1000 * kf * f - 1000 * kb * b;
    for (int i = 0; i < 3; ++i) {
      const int l = r.reactant[i], h = r.product[i];
      if (h != ns) ws[h] += g.species[h].mass * rate;
      if (l != ns) ws[l] -= g.species[l].mass * rate;
    }
  }
}

__device__ inline double RelaxationTime(const Gas& g, const Species& sp, const double* v, double t, double pressure,
                                         double tFactor, double mol, double number) {
  double num = 0, den = 0;
  for (int j = 0; j < g.ns; ++j) {
    const double x = (v[j] / g.species[j].mass) / mol;
    const double tau = 101325.0 / pressure * exp(sp.mwA[j] * (tFactor - sp.mwB[j]) - 18.42);
    num += x;
    den += x / tau;
  }
  const double speed = sqrt(8.0 * g.ru * t / (g.pi * sp.mass));
  const double crossSection = 3.e-21 * 2.5e9 / (t * t);
  return num / den + 1.0 / (crossSection * speed * number);
}

template <int ND>
__device__ inline double Sources(const Gas& g, const double* v, bool frozen, double* ws) {
#ifdef SU2_CUDA_MPP
  if (g.mutation) return rrho::Sources(g,v,frozen,ws);
#endif
  const int ns = g.ns;
  const double t = v[ns], tv = v[ns + 1], pressure = v[ns + ND + 2];
  double number = 0, mol = 0;
  for (int s = 0; s < ns; ++s) {
    ws[s] = 0;
    mol += v[s] / g.species[s].mass;
    number += v[s] / g.species[s].mass * g.avogadro;
  }
  if (!frozen) ProductionRates(g, v, number, ws);
  if (g.thermal.enabled) {
    double rhoEve = 0.;
    for (int i = 0; i < 5; ++i) rhoEve += v[i] * su2::thermal::Properties(g.thermal, i, t, tv).eve;
    const auto q = su2::thermal::Sources(g.thermal, v, t, tv, pressure, v[ns + ND + 7], rhoEve, frozen ? nullptr : ws);
    return q.vt + q.chem;
  }
  double vt = 0, chemistry = 0;
  const double tFactor = pow(t, -1.0 / 3.0);
  for (int s = 0; s < ns; ++s) {
    const auto& sp = g.species[s];
    if (!sp.thetaV) continue;
    const double tau = RelaxationTime(g, sp, v, t, pressure, tFactor, mol, number);
    const double ev = VibrationalEnergy(g, sp, tv);
    vt += v[s] * (VibrationalEnergy(g, sp, t) - ev) / tau;
    chemistry += ws[s] * ev;
  }
  return vt + chemistry;
}

}  // namespace su2gpu::nemo
