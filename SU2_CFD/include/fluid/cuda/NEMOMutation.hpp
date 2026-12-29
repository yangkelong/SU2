/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include "NEMOGas.hpp"
#include <vector>

namespace su2gpu::nemo {

// Device representation of a Mutation++ ChemNonEqTTv mixture. Only the host
// builder includes Mutation++ / Eigen. Energies use the library's own R and
// ground-state offsets. SU2 still owns the pressure law and its derivatives.
enum class RatePool { T, Tv, Park };
struct MutationReaction {
  int reactant[3], product[3];  // -1 terminates the list
  RatePool forward, backward;
  double lnA, power, activation, efficiency[maxSpecies];
  bool reversible, thirdBody, electronImpact;
};

struct MutationTable {
  static constexpr int maxRates = 100, maxModes = 24, polynomialSize = 6;
  double ru, kb, park, atm;
  double shift[maxSpecies], gibbs[maxSpecies], rotation[maxSpecies], sigma[maxSpecies];
  double mu[maxSpecies][maxSpecies], vibrators[maxSpecies][maxModes];
  int modes[maxSpecies], charge[maxSpecies];
  bool referenceEnthalpy;
  double diffusionH[maxSpecies];

  // Debye-Hueckel integrals depend on both electron density and temperature.
  // Keep the library's reduced knots, rescale and interpolate on device.
  static constexpr int knots = 26, channels = 16;
  double coulomb[knots][channels+1], impactLength, debyeSquared;
  MutationReaction reaction[maxRates];

  // Flat tabulations. Each row starts with the temperature. The electronic
  // moments retain the original RRHO knots and linear interpolation. A row of
  // the collision table holds local polynomial coefficients and its upper T.
  int ne, nc, stride, terms;
  const double *electronic, *collision;
};

struct MutationStorage {
  MutationTable table{};
  std::vector<double> electronic, collision;
};

}  // namespace su2gpu::nemo
