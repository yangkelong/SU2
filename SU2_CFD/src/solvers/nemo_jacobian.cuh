/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Included by CNEMOGPU.cu inside the device implementation namespace.
// Native SU2_NONEQ, same approximate linearization as the native NEMO numerics.
template <unsigned ns, unsigned dim>
struct Derivatives {
  static constexpr int en = ns + dim, nv = en + 2;
  double dp[nv], dt[nv], dv[nv], da[nv];

  // Native ComputeConsistentExtrapolation updates eve and gamma only.
  // Its zero-initialized dPdU is used for a valid reconstructed side.
  // Retain the explicit dependence of sound speed on species and density.
  __device__ void SetExtrapolated(const Gas& g, const double* v) {
    const double cv = v[nv + 4], rho = v[nv + 1], a = v[nv + 3];
    for (int k = 0; k < nv; ++k) {
      dp[k] = da[k] = 0;
      if (k < ns)
        da[k] = (g.ru / g.species[k].mass / cv * v[nv] / rho - v[nv] / (rho * rho)) / (2 * a);
      if (g.electrons && g.fluxElectrons && k == 0) da[k] = -v[nv] / (2 * a * rho * rho);
    }
  }

  __device__ void Set(const Gas& g, const double* v, const double* eve) {
    if constexpr (ns == 5) {
      if (g.thermal.enabled) return su2::thermal::StateJacobian(g.thermal, dim, v, dt, dv, dp, da);
    }
    const double cv = v[nv + 4], cvve = v[nv + 5], rho = v[nv + 1], a = v[nv + 3];
    double mol = 0, v2 = 0;
    for (int s = 0; s < ns; ++s) mol += v[s] / g.species[s].mass;
    for (int k = 0; k < dim; ++k) v2 += v[ns + 2 + k] * v[ns + 2 + k];
    const double beta = g.ru * mol / cv;
    for (int s = 0; s < ns; ++s) {
      const auto& sp = g.species[s];
      const double ef = sp.formation - g.ru / sp.mass * sp.reference;
      const double q = -ef + 0.5 * v2 + sp.cvTR * (sp.reference - v[ns]);
      dt[s] = q / cv;
      dv[s] = cvve > 0 ? -eve[s] / cvve : 0.;
      dp[s] = v[ns] * g.ru / sp.mass + beta * q;
      if (g.electrons) {
        // Follow CNEMOGas::ComputedPdU with the electron in slot zero.
        const double re = g.ru / g.species[0].mass, alpha = v[0] * re / cvve;
        if (s == 0) {
          dt[s] = 0;
          dp[s] = beta * (-ef + 0.5 * v2) + re * v[ns + 1] * (1 + 1.5 * alpha);
          if (g.fluxElectrons) {
            da[s] = (1 + beta) * (dp[s] - v[nv] / rho) / (2 * a * rho);
            continue;
          }
        } else {
          // CNEMOGas::ComputedPdU assigns heavy-species entries only up to nHeavy-1.
          if (s == ns - 1) dp[s] = 0.;
          dp[s] -= alpha * eve[s];
        }
      }
      da[s] = ((g.ru / sp.mass - sp.cvTR * beta) / cv * v[nv] / rho +
               (1 + beta) / rho * (dp[s] - v[nv] / rho)) / (2 * a);
    }
    for (int k = ns; k < nv; ++k) {
      const double c = k < en ? -v[k + 2] : (k == en ? 1.0 : -1.0);
      dt[k] = c / cv;
      dv[k] = k == en + 1 && cvve > 0 ? 1.0 / cvve : 0.0;
      dp[k] = beta * c;
      if (g.electrons && k == en + 1) dp[k] += v[0] * g.ru / g.species[0].mass / cvve;
      da[k] = (1 + beta) * dp[k] / (2 * rho * a);
    }
  }
};

// Differentiate the concentration product without dividing by a species
// density. Zero initial concentrations and repeated species are both common.
__device__ inline double Concentrations(const Gas& g, const int* ids, const double* v, double* grad) {
  double product = 1000.0;
  for (int i = 0; i < 3; ++i) {
    const int s = ids[i];
    if (s == g.ns) continue;
    product *= .001 * v[s] / g.species[s].mass;
    double d = 1.0 / g.species[s].mass;
    for (int j = 0; j < 3; ++j)
      if (j != i && ids[j] != g.ns) d *= .001 * v[ids[j]] / g.species[ids[j]].mass;
    grad[s] += d;
  }
  return product;
}

struct RateSlope {
  double t, tr, ve;
  __device__ RateSlope(double temp, double tv, double a, double b) {
    const double x = ReactionTemperatureProduct(temp, tv, a, b);
    const double delta = x - 800, h = sqrt(delta * delta + 80 * 80);
    t = 0.5 * (x + 800 + h);
    const double scale = 0.5 * (1 + delta / h) * x;
    tr = scale * a / temp;
    ve = scale * b / tv;
  }
};

template <unsigned ns, unsigned dim>
__device__ void SourceJacobian(const Gas& g, const double* v, const double* eve, const Derivatives<ns, dim>& d,
                               bool frozen, double* jac, [[maybe_unused]] double vtLimit = -1.) {
#ifdef SU2_CUDA_MPP
  if (g.mutation) return rrho::SourceJacobian(g, dim, v, eve, frozen, jac, vtLimit);
#endif
  if constexpr (ns == 5) {
    if (g.thermal.enabled)
      return su2::thermal::SourceJacobian(g.thermal, g.kinetics, dim, v, frozen, jac, vtLimit);
  }
  constexpr int nv = ns + 2 + dim, vib = nv - 1;
  const double temp = v[ns], tv = v[ns + 1];
  double number = 0, mol = 0, cvve[ns];
  for (int s = 0; s < ns; ++s) {
    mol += v[s] / g.species[s].mass;
    number += v[s] / g.species[s].mass * g.avogadro;
    cvve[s] = VibElectronic(g, g.species[s], tv).cv;
  }
  // CSU2TCLib::ChemistryJacobian holds the equilibrium table row fixed.
  const int nr = frozen ? 0 : g.nr;
  const EquilibriumInterval interval(number * 1.e-6);
  for (int k = 0; k < nr; ++k) {
    const auto& r = g.reactions[k];
    const RateSlope f(temp, tv, r.af, r.bf), b(temp, tv, r.ab, r.bb);
    double dlog;
    const double kf = Arrhenius(r, f.t);
    const double kb = Arrhenius(r, b.t) / Equilibrium(r, interval, b.t, &dlog);
    double df[nv]{}, db[nv]{};
    const double forward = kf * Concentrations(g, r.reactant, v, df);
    const double backward = kb * Concentrations(g, r.product, v, db);
    const double sf = forward * (r.eta / f.t + r.theta / (f.t * f.t));
    const double sb = backward * (r.eta / b.t + r.theta / (b.t * b.t) - dlog);
    for (int j = 0; j < nv; ++j) {
      const double dr = sf * (f.tr * d.dt[j] + f.ve * d.dv[j]) + kf * df[j]
                      - sb * (b.tr * d.dt[j] + b.ve * d.dv[j]) - kb * db[j];
      for (int a = 0; a < 6; ++a) {
        const int s = a % 2 ? r.reactant[a / 2] : r.product[a / 2];
        if (s == g.ns) continue;
        const double m = a % 2 ? -g.species[s].mass : g.species[s].mass;
        jac[s * nv + j] += m * dr;
        jac[vib * nv + j] += m * dr * eve[s] + m * (forward - backward) * cvve[s] * d.dv[j];
      }
    }
  }
  // GetEveSourceTermJacobian freezes tau, uses the full mode heat
  // capacities but the vibrational-only equilibrium energy.
  const double factor = pow(temp, -1.0 / 3.0);
  for (int s = 0; s < ns; ++s) {
    const auto& sp = g.species[s];
    const double tau = RelaxationTime(g, sp, v, temp, v[nv], factor, mol, number);
    const double cvEq = VibElectronic(g, sp, temp).cv;
    for (int j = 0; j < nv; ++j)
      jac[vib * nv + j] += v[s] / tau * (cvEq * d.dt[j] - cvve[s] * d.dv[j]);
    jac[vib * nv + s] += (VibrationalEnergy(g, sp, temp) - eve[s]) / tau;
  }
}

// Left or right partial derivative of the face flux. At boundaries only
// the interior (left) block enters the matrix, including at the outlet.
template <unsigned ns, unsigned dim, bool left>
__device__ void FaceJacobian(const Gas& gas, const AusmInterface<ns, dim>& face, const double* l, const double* r,
                             const double* el, const double* er, const Derivatives<ns, dim>& d, double* block,
                             double commonSound = 0.) {
  constexpr int en = ns + dim, nv = en + 2;
  const double mf = face.ml + face.mr;
  const bool upstream = left == (mf >= 0);
  const auto* up = mf >= 0 ? l : r;
  const auto* ev = mf >= 0 ? el : er;
  const auto* v = left ? l : r;
  const double m = left ? face.a : face.b;
  const double rho = v[nv + 1], a = v[nv + 3];
  double fc[nv]{};
  for (int s = 0; s < ns; ++s) {
    fc[s] = up[s];
    fc[en + 1] += up[s] * ev[s] / up[nv + 1];
  }
  fc[en + 1] *= up[nv + 1];
  for (int k = 0; k < dim; ++k) fc[ns + k] = up[nv + 1] * up[ns + 2 + k];
  fc[en] = up[nv + 1] * up[nv + 2];
  double sound = commonSound > 0. ? commonSound : up[nv + 3];
  // At stagnation both ranks must take the same derivative of the split
  // flux. fc is the left state here and every term multiplied by mf vanishes.
  if ((gas.mutation || gas.thermal.enabled) && mf == 0.) {
    const double ar = commonSound > 0. ? commonSound : r[nv + 3];
    double eveR = 0.;
    for (int s = 0; s < ns; ++s) {
      eveR += r[s] * er[s] / r[nv + 1];
      fc[s] = 0.5 * (sound * fc[s] + ar * r[s]);
    }
    for (int k = ns; k < en; ++k)
      fc[k] = 0.5 * (sound * fc[k] + ar * (r[nv + 1] * r[k + 2]));
    fc[en] = 0.5 * (sound * fc[en] + ar * (r[nv + 1] * r[nv + 2]));
    fc[en + 1] = 0.5 * (sound * fc[en + 1] + ar * (r[nv + 1] * eveR));
    sound = 1.;
  }
  for (int j = 0; j < nv; ++j) {
    double dm = 0, dp = 0;
    if (upstream || fabs(mf) <= 1) {
      const double vn = left ? face.vl : face.vr;
      const double du = j < ns ? -vn : (j < en ? face.unit[j - ns] : 0.);
      const double dm0 = du / (rho * a) - vn / (a * a) * d.da[j];
      if (fabs(m) <= 1) {
        constexpr double sign = left ? 1 : -1;
        const double q = m + sign;
        dm = 0.5 * sign * q * dm0;
        dp = 0.25 * q * (d.dp[j] * q * (2 - sign * m) + v[nv] * dm0 * (3 - 3 * sign * m));
      } else {
        dm = dm0;
        dp = d.dp[j];
      }
    }
    for (int i = 0; i < nv; ++i) {
      double val = 0;
      if (upstream) {
        const double df = (i == j ? 1. : 0.) + (i == en ? d.dp[j] : 0.);
        val = mf * (fc[i] * d.da[j] + a * df);
      }
      val += dm * fc[i] * sound;
      if (i >= ns && i < en) val += dp * face.unit[i - ns];
      block[i * nv + j] = val * face.area;
    }
  }
}

template <unsigned ns, unsigned dim>
__device__ void AddWall(const double* n, const double* v, const double* u, const Derivatives<ns, dim>& d,
                        bool pressureOnly, double* diag) {
  constexpr int en = ns + dim, nv = en + 2;
  for (int k = 0; k < dim; ++k) {
    const int col = ns + k;
    for (int j = 0; j < nv; ++j) diag[col * nv + j] += d.dp[j] * n[k];
    // Mutation++ uses the exact pressure-only wall flux linearization.
    if (pressureOnly) continue;
    for (int s = 0; s < ns; ++s) diag[s * nv + col] += v[s] / v[nv + 1] * n[k];
    for (int j = 0; j < dim; ++j) diag[(ns + j) * nv + col] += v[ns + 2 + j] * n[k];
    diag[en * nv + col] += v[nv + 2] * n[k];
    diag[(en + 1) * nv + col] += u[en + 1] / v[nv + 1] * n[k];
  }
}
