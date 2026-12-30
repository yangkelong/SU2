/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#include "../../include/fluid/cuda/NEMOGas.hpp"
#include "../../include/fluid/CSU2TCLib.hpp"

su2gpu::nemo::Gas CNEMOGasTableBuilder::Build(CSU2TCLib& model, bool viscous) {
  using namespace su2gpu::nemo;
  Gas gas{};
  if (model.kinetics) gas.kinetics = *model.kinetics;
  if (model.thermo) gas.thermal = *model.thermo;
  gas.ns = model.nSpecies;
  gas.nr = model.nReactions;
  gas.electrons = model.ionization ? 1 : 0;
  if (!((model.gas_model == "ARGON" && gas.ns == 1 && gas.nr == 0) ||
        (model.gas_model == "N2" && gas.ns == 2 && gas.nr == 2) ||
        (model.gas_model == "AIR-5" && gas.ns == 5 && gas.nr == 17) ||
        (model.gas_model == "AIR-7" && gas.ns == 7 && gas.nr == 22)) ||
      (model.ionization != (gas.ns == 7)))
    SU2_MPI::Error("Unexpected SU2_NONEQ species, ionization or reaction layout.", CURRENT_FUNCTION);
  gas.ru = model.Ru;
  gas.avogadro = AVOGAD_CONSTANT;
  gas.pi = PI_NUMBER;
  const auto& cv = model.GetSpeciesCvTraRot();
  for (int s = 0; s < gas.ns; ++s) {
    auto& p = gas.species[s];
    p.index = s;
    p.electron = s < gas.electrons;
    p.mass = model.MolarMass[s];
    p.cvTR = cv[s];
    gas.transport.rotation[s] = model.RotationModes[s];
    p.thetaV = model.CharVibTemp[s];
    p.formation = model.Enthalpy_Formation[s];
    p.reference = model.Ref_Temperature[s];
    p.levels = model.nElStates[s];
    if (p.levels > maxLevels) SU2_MPI::Error("Too many electronic levels in CUDA NEMO.", CURRENT_FUNCTION);
    for (int l = 0; l < p.levels; ++l) {
      p.thetaE[l] = model.CharElTemp(s, l);
      p.degeneracy[l] = model.ElDegeneracy(s, l);
    }
    for (int j = 0; j < gas.ns; ++j) {
      const double mu = p.mass * model.MolarMass[j] / (p.mass + model.MolarMass[j]);
      p.mwA[j] = 1.16e-3 * sqrt(mu) * pow(p.thetaV, 4.0 / 3.0);
      p.mwB[j] = 0.015 * pow(mu, 0.25);
    }
  }

  // The native helper reuses a single scratch table for all reactions.
  const auto saved = model.RxnConstantTable;
  for (int k = 0; k < gas.nr; ++k) {
    auto& r = gas.reactions[k];
    for (int i = 0; i < 3; ++i) {
      r.reactant[i] = model.Reactions(k, 0, i);
      r.product[i] = model.Reactions(k, 1, i);
    }
    r.coefficient = model.ArrheniusCoefficient[k];
    r.eta = model.ArrheniusEta[k];
    r.theta = model.ArrheniusTheta[k];
    r.af = model.Tcf_a[k];
    r.bf = model.Tcf_b[k];
    r.ab = model.Tcb_a[k];
    r.bb = model.Tcb_b[k];
    model.GetChemistryEquilConstants(k);
    for (int row = 0; row < 6; ++row)
      for (int c = 0; c < 5; ++c) r.equilibrium[row][c] = model.RxnConstantTable(row, c);
  }
  model.RxnConstantTable = saved;
  if (viscous) {
    auto& tr = gas.transport;
    using Method = TransportTable::Method;
    switch (model.Kind_TransCoeffModel) {
      case TRANSCOEFFMODEL::WILKE: tr.method = Method::Wilke; break;
      case TRANSCOEFFMODEL::GUPTAYOS: tr.method = Method::GuptaYos; break;
      case TRANSCOEFFMODEL::SUTHERLAND: tr.method = Method::Sutherland; break;
      default: SU2_MPI::Error("Unsupported SU2_NONEQ transport model.", CURRENT_FUNCTION);
    }
    tr.kB = BOLTZMANN_CONSTANT;
    tr.electronCgs = FUND_ELEC_CHARGE_CGS;
    tr.tRef = model.T_ref_suth;
    tr.muRef = model.mu_ref[0];
    tr.kRef = model.k_ref[0];
    tr.sm = model.Sm_ref[0];
    tr.sk = model.Sk_ref[0];
    const double coulomb[4][3] = {{model.D1_a, model.C1_a, model.c1_a}, {model.D1_r, model.C1_r, model.c1_r},
                                  {model.D2_a, model.C2_a, model.c2_a}, {model.D2_r, model.C2_r, model.c2_r}};
    for (int k = 0; k < 4; ++k) std::copy_n(coulomb[k], 3, tr.coulomb[k]);
    for (int s = 0; s < gas.ns; ++s) {
      for (int k = 0; k < 2; ++k) tr.recombination[s][k] = model.CatRecombTable(s, k);
      for (int k = 0; k < 3; ++k) tr.blottner[s][k] = model.Blottner(s, k);
      for (int j = 0; j < gas.ns; ++j) {
        for (int k = 0; k < 4; ++k) {
          tr.omega11[s][j][k] = model.Omega11(s, j, k);
          tr.omega22[s][j][k] = model.Omega22(s, j, k);
        }
      }
    }
  }
  return gas;
}
