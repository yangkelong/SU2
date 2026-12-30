/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOTransfer2T.hpp
 *  \brief Neutral AIR-5 vibrational-electronic energy transfer for CPU and CUDA.
 */
#pragma once

#include <cmath>

#include "NEMOThermoData.hpp"

namespace su2::thermal {

struct Transfer {
  double vt, chem;  // Contributions to the second energy equation [W/m^3].
};

/*! Evaluate the local source before volume weighting and residual limiting.
 * Partial densities [kg/m^3] and production rates [kg/(m^3 s)] follow N2, O2,
 * NO, N, O. Pass nullptr for frozen chemistry. T and Tv are in K, pressure
 * in Pa, rhoCvve in J/(m^3 K) and rhoEve in J/m^3. The caller selects the table.
 */
#if defined(__CUDACC__)
__host__ __device__
#endif
inline Transfer Sources(const Table& db, const double* rho, double t, double tv, double pressure, double rhoCvve,
                        double rhoEve, const double* omega) {
  Transfer source{};
  double mol[5], total = 0., density = 0.;
  for (int i = 0; i < 5; ++i) {
    mol[i] = rho[i] / db.sp[i].mass;  // kmol/m^3
    total += mol[i];
    density += rho[i];
  }
  if (density <= 0.) return source;

  // Recombination can produce molecules even in a purely atomic mixture.
  if (omega) {
    if (t > 0.) {
      source.chem = (rhoEve / density) * (omega[0] + omega[1] + omega[2]);
    } else {
      for (int i = 0; i < 5; ++i) source.chem -= db.sp[i].hRef * omega[i];
    }
  }

  const double molecules = mol[0] + mol[1] + mol[2];
  if (molecules <= 0. || total <= 0. || pressure <= 0. || rhoCvve <= 0. || t == tv) return source;

  // Only the collision laws see the 200 K floor. The driving difference uses T and Tv directly.
  const double temp = t < 200. ? 200. : t;
  const double invCbrt = 1. / std::cbrt(temp);
  const double atm = pressure / 101325.;
  const double ratio = 50000. / temp;
  const double sigma = 1.e-21 * ratio * ratio;  // Park limiting cross section [m^2]
  double frequency = 0.;
  for (int i = 0; i < 3; ++i) {
    if (mol[i] == 0.) continue;
    const double mi = db.sp[i].mass;
    // Millikan-White: average the pair frequencies over ALL heavy collision partners.
    double collisions = 0.;
    for (int j = 0; j < 5; ++j) {
      const double mj = db.sp[j].mass;
      const double mu = mi * mj / (mi + mj);
      const double a = db.sp[i].alantel * std::sqrt(2. * mu / mi);
      const double b = 0.015 * std::sqrt(std::sqrt(mu));
      collisions += mol[j] * std::exp(18.42 - a * (invCbrt - b));
    }
    const double rateMW = atm * (collisions / total);
    const double ratePark = total * sigma * std::sqrt(temp / mi) / 1.1412e-29;
    // Add the two relaxation times before averaging the resulting molecular frequencies.
    if (ratePark > 0.) frequency += (mol[i] / molecules) * rateMW / (1. + rateMW / ratePark);
  }
  source.vt = rhoCvve * (t - tv) * frequency;
  return source;
}

}  // namespace su2::thermal
