/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include "../../../../Common/include/physics/NEMOKinetics.hpp"
#include "../../../../Common/include/physics/NEMOThermoData.hpp"

class CSU2TCLib;
class CMutationTCLib;

namespace su2gpu::nemo {

struct MutationTable;
struct MutationStorage;

/* Immutable snapshot of SU2_NONEQ or Mutation++ for one initial upload.
 * All native gases share the same 3-to-3 reaction layout. AIR-7 orders the electron first. */
#if defined(HAVE_MPP) || defined(SU2_CUDA_MPP)
// CNEMOEulerVariable stores at most 25 primitive variables. The 2D
// Euler layout has the smallest overhead (10 slots, leaving 15 species).
constexpr int maxSpecies = 15;
#else
constexpr int maxSpecies = 7;
#endif
constexpr int maxReactions = 22, maxLevels = 16;
struct Species {
  double mass, cvTR, thetaV, formation, reference;
  int levels, index;
  bool electron;
  double thetaE[maxLevels], degeneracy[maxLevels];
  double mwA[maxSpecies], mwB[maxSpecies];
};

struct Reaction {
  int reactant[3], product[3];  // ns denotes an unused slot
  double coefficient, eta, theta, af, bf, ab, bb;
  double equilibrium[6][5];
};

struct TransportTable {
  enum class Method { None, Wilke, GuptaYos, Sutherland, ChapmanEnskog };
  Method method;
  double rotation[maxSpecies], blottner[maxSpecies][3];
  double omega11[maxSpecies][maxSpecies][4], omega22[maxSpecies][maxSpecies][4];
  int recombination[maxSpecies][2];
  double electronCgs, kB, muRef, kRef, sm, sk, tRef, coulomb[4][3];
};

struct Transport {
  double diff[maxSpecies], mu, ktr, kve;
};

struct Gas {
  int ns, nr, electrons;
  // CNEMONumerics takes nEl from IONIZATION independently of the
  // thermochemistry library, which always includes electrons for AIR-7.
  int fluxElectrons = 0;
  double fixedTve;  // Monatomic flow uses the prescribed free-stream value.
  double ru, avogadro, pi;
  Species species[maxSpecies];
  Reaction reactions[maxReactions];
  TransportTable transport;
  su2::thermal::Table thermal{};
  su2::kinetics::Mechanism kinetics{};  // Included in the single immutable gas upload.
  // Null on the native path. The owner is MutationStorage on the CPU,
  // or Flow on the device. The host pointer is never used in a kernel.
  const MutationTable* mutation = nullptr;
};

}  // namespace su2gpu::nemo

struct CNEMOGasTableBuilder {
  static su2gpu::nemo::Gas Build(CSU2TCLib& model, bool viscous = false);
  static su2gpu::nemo::Gas Build(CMutationTCLib& model, su2gpu::nemo::MutationStorage& data, bool viscous);
};
