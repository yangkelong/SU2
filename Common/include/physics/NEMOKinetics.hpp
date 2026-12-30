/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOKinetics.hpp
 *  \brief Fixed-size AIR-5 two-temperature reaction rates for CPU and CUDA.
 */
#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define SU2_KINETICS_HD __host__ __device__
#else
#define SU2_KINETICS_HD
#endif

namespace su2::kinetics {

/*! Arrhenius coefficients, T exponents in the control temperatures, forward and
 * reverse temperature limits [K], collider efficiencies and coefficients for ln(Kc).
 * Concentrations use mol/cm^3 in both the rate and equilibrium laws. */
struct Reaction {
  double A, b, theta, af, ab, tmin, tmax, tminBack, tmaxBack, eff[5], kc[5];
};

struct Mechanism {
  bool enabled = false;
  Reaction reactions[5]{};
};

/*! Progress rates are in mol/(cm^3 s). For exchange reactions cm is unity. */
struct Rate {
  double tf, tb, kf, kb, lnKc, cm, qf, qb, net;
};

namespace detail {
SU2_KINETICS_HD inline double ControlTemperature(double T, double Tv, double a, double lo, double hi) {
  double t = T;
  if (a != 1.0 && T != Tv) t = a == 0.0 ? Tv : std::pow(T, a) * std::pow(Tv, 1.0 - a);
  return t < lo ? lo : (t > hi ? hi : t);
}
}  // namespace detail

/*! Evaluate a selected TABLE_2T mechanism. The caller checks mech.enabled.
 * All species vectors follow N2, O2, NO, N, O. Inputs are molar masses [kg/kmol],
 * partial densities [kg/m^3] and positive T, Tv [K]. Overwrite the five raw mass
 * sources [kg/(m^3 s)] and optionally five diagnostic records in reaction order. */
SU2_KINETICS_HD inline void Evaluate(const Mechanism& mech, const double* mass, const double* rho, double T, double Tv,
                                     double* omega, Rate* rates = nullptr) {
  enum { N2, O2, NO, N, O };
  double c[5];
  for (int s = 0; s < 5; ++s) c[s] = 1.e-3 * rho[s] / mass[s];

  // N2, O2, NO dissociation with a collider, then N2 + O <=> NO + N and NO + O <=> O2 + N.
  const double forward[5] = {c[N2], c[O2], c[NO], c[N2] * c[O], c[NO] * c[O]};
  const double reverse[5] = {c[N] * c[N], c[O] * c[O], c[N] * c[O], c[NO] * c[N], c[O2] * c[N]};
  double q[5];
  for (int i = 0; i < 5; ++i) {
    const auto& r = mech.reactions[i];
    const double tf = detail::ControlTemperature(T, Tv, r.af, r.tmin, r.tmax);
    const double tb = detail::ControlTemperature(T, Tv, r.ab, r.tminBack, r.tmaxBack);
    const double z = 1.e4 / tb;
    const double lnKc = r.kc[0] / z + r.kc[1] + r.kc[2] * std::log(z) + r.kc[3] * z + r.kc[4] * z * z;

    // Evaluate k(Tb)/Kc(Tb) in log space to avoid underflow of either factor before division.
    const double lnA = std::log(r.A);
    const double kf = std::exp(lnA + r.b * std::log(tf) - r.theta / tf);
    const double kb = std::exp(lnA + r.b * std::log(tb) - r.theta / tb - lnKc);
    double cm = 1.0;
    if (i < 3) {
      cm = 0.0;
      for (int s = 0; s < 5; ++s) cm += r.eff[s] * c[s];
    }
    const double qf = kf * forward[i] * cm;
    const double qb = kb * reverse[i] * cm;
    q[i] = qf - qb;
    if (rates) rates[i] = {tf, tb, kf, kb, lnKc, cm, qf, qb, q[i]};
  }

  // Convert net mol/(cm^3 s) to kmol/(m^3 s) and apply molar masses once.
  omega[N2] = 1.e3 * mass[N2] * (-q[0] - q[3]);
  omega[O2] = 1.e3 * mass[O2] * (-q[1] + q[4]);
  omega[NO] = 1.e3 * mass[NO] * (-q[2] + q[3] - q[4]);
  omega[N] = 1.e3 * mass[N] * (2.0 * q[0] + q[2] + q[3] + q[4]);
  omega[O] = 1.e3 * mass[O] * (2.0 * q[1] + q[2] - q[3] - q[4]);
}

}  // namespace su2::kinetics

#undef SU2_KINETICS_HD
