/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOThermoJac.hpp
 *  \brief Neutral AIR-5 derivatives of the two-temperature state on CPU and CUDA.
 */
#pragma once

#include "NEMOThermo2T.hpp"

namespace su2::thermal {

namespace detail {

struct CapacitySlopes {
  double tr, ve;
};

/*! Differentiate the selected heat-capacity branch, including blend weights. */
#if defined(__CUDACC__)
__host__ __device__
#endif
inline CapacitySlopes HeatSlopes(const Table& db, int i, double tv) {
  const double r = db.ru / db.sp[i].mass;
  const auto f = Fit(db.sp[i], tv);
  const double cp = r * f.cp, dcp = r * f.dcp;
  if (cp - (i < 3 ? 3.5 : 2.5) * r < minFraction * cp)
    return {(1. - minFraction) * dcp, minFraction * dcp};
  return {0., dcp};
}

}  // namespace detail

/*! Partial derivative of species cvve with respect to Tv [J/(kg K^2)]. */
#if defined(__CUDACC__)
__host__ __device__
#endif
inline double CvveSlope(const Table& db, int i, double tv) {
  return detail::HeatSlopes(db, i, tv).ve;
}

/*! Each requested row has 5 + dim + 2 columns in the order (rho_s, momentum,
 * rhoE, rhoEve). Supply the SU2 primitive state (rho_s, T, Tv, velocity, p,
 * rho, h, a, rhoCvtr, rhoCvve). Null row pointers are allowed independently.
 * At a branch boundary this uses the same side of the fit as Properties().
 */
#if defined(__CUDACC__)
__host__ __device__ __noinline__
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void StateJacobian(const Table& db, int dim, const double* v, double* dt, double* dv, double* dp, double* da) {
  if (!dt && !dv && !dp && !da) return;
  const int en = 5 + dim, p = en + 2;
  const double t = v[5], tv = v[6], pressure = v[p], rho = v[p + 1], sound = v[p + 3];
  const double capacity = v[p + 4], modeCapacity = v[p + 5];
  double kinetic = 0.;
  for (int d = 0; d < dim; ++d) kinetic += .5 * v[7 + d] * v[7 + d];

  double eve[5], cvtr[5], rhoR = 0., modeSlope = 0., capacitySlope = 0.;
  for (int i = 0; i < 5; ++i) {
    SpeciesDerivatives d;
    const auto state = detail::Modes(db, i, t, tv, d);
    eve[i] = state.eve;
    cvtr[i] = state.cvtr;
    rhoR += v[i] * (db.ru / db.sp[i].mass);
    modeSlope += v[i] * d.devedtv;
    capacitySlope += v[i] * detail::HeatSlopes(db, i, tv).tr;
  }

  // At a turning point the inverse of the vibrational energy has no finite
  // derivative. Freeze Tv only in this local linearization. Retain the sign
  // of every resolvable slope, including on decreasing energy branches.
  const double invSlope = std::fabs(modeSlope) > 1.e-8 * modeCapacity ? 1. / modeSlope : 0.;
  const double gammaMinusOne = rhoR / capacity, gamma = 1. + gammaMinusOne;
  for (int j = 0; j < en + 2; ++j) {
    const bool species = j < 5;
    const double r = species ? db.ru / db.sp[j].mass : 0.;
    const double dTv = (species ? -eve[j] : (j == en + 1 ? 1. : 0.)) * invSlope;
    const double dC = (species ? cvtr[j] : 0.) + capacitySlope * dTv;

    // rhoE - rhoEve - |momentum|^2/(2 rho) =
    // sum rho_s (hRef_s - R_s Tref) + rhoCvtr(Tv) (T - Tref).
    double dEnergy;
    if (species) dEnergy = kinetic - db.sp[j].hRef + r * detail::referenceT;
    else if (j < en) dEnergy = -v[j + 2];
    else dEnergy = j == en ? 1. : -1.;
    const double dT = (dEnergy - (t - detail::referenceT) * dC) / capacity;
    const double dP = t * r + rhoR * dT;
    if (dt) dt[j] = dT;
    if (dv) dv[j] = dTv;
    if (dp) dp[j] = dP;
    if (da) {
      const double dGamma = (r - gammaMinusOne * dC) / capacity;
      da[j] = (gamma * dP + pressure * dGamma - (species ? sound * sound : 0.)) / (2. * sound * rho);
    }
  }
}

}  // namespace su2::thermal
