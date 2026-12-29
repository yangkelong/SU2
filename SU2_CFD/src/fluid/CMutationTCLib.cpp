/*!
 * \file CMutationTCLib.cpp
 * \brief Source of the Mutation++ 2T nonequilibrium gas model.
 * \author C. Garbacz
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#if defined(HAVE_MPP) && !defined(CODI_REVERSE_TYPE) && !defined(CODI_FORWARD_TYPE)

#include "../../include/fluid/CMutationTCLib.hpp"
#include "../../include/fluid/cuda/NEMOMutationDerivative.hpp"
#include <algorithm>

namespace {
// The library caches Debye-Huckel collision integrals using an absolute
// tolerance of 1e-10 for changes in temperature and Debye length combined.
// An electron density perturbation at fixed Tv can fall below that threshold.
// Query at a different electron temperature first, then restore the requested
// state. Only the collision integral is queried at the auxiliary temperature.
void SetElectronTransferState(Mutation::Mixture& gas, const double* rho, const double* temp) {
  const double probe[] = {temp[0], temp[1] < 40000. ? temp[1] + 1. : temp[1] - 1.};
  gas.setState(rho, probe, 1);
  gas.collisionDB().Q11ei();
  gas.setState(rho, temp, 1);
}
}  // namespace

CMutationTCLib::CMutationTCLib(const CConfig* config, unsigned short val_nDim)
    : CNEMOGas(config, val_nDim), implicitSource(config->GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT) {

  Mutation::MixtureOptions opt(gas_model);
  string transport_model;

  /* Allocating memory*/
  Cv_ks.resize(nEnergyEq*nSpecies,0.0);
  es.resize(nEnergyEq*nSpecies,0.0);
  omega_vec.resize(1,0.0);
  sourceWork.resize(9 * nSpecies + 2);
  CatRecombTable.resize(nSpecies,2) = 0;

  /*--- Set up inputs to define type of mixture in the Mutation++ library ---*/

  /*--- Define transport model ---*/
  if(Kind_TransCoeffModel == TRANSCOEFFMODEL::WILKE)
    transport_model = "Wilke";
  else if (Kind_TransCoeffModel == TRANSCOEFFMODEL::GUPTAYOS)
    transport_model = "Gupta-Yos";
  else if (Kind_TransCoeffModel == TRANSCOEFFMODEL::CHAPMANN_ENSKOG)
    transport_model = "Chapmann-Enskog_LDLT";

  opt.setStateModel("ChemNonEqTTv");
  if (frozen) opt.setMechanism("none");
  opt.setViscosityAlgorithm(transport_model);
  opt.setThermalConductivityAlgorithm(transport_model);

  /* Initialize mixture object */
  mix.reset(new Mutation::Mixture(opt));

  // x1000 to have Molar Mass in kg/kmol
  for(iSpecies = 0; iSpecies < nSpecies; iSpecies++)
    MolarMass[iSpecies] = 1000* mix->speciesMw(iSpecies);

  if (mix->hasElectrons()) { nHeavy = nSpecies-1; nEl = 1; }
  else { nHeavy = nSpecies; nEl = 0; }

  /*--- Set up catalytic recombination table. ---*/
  // Creation/Destruction (+1/-1), Index of monoatomic reactants
  // Monoatomic species (N,O) recombine into diaatomic (N2, O2) species
  if (gas_model == "N2") {
    CatRecombTable(0,0) =  1; CatRecombTable(0,1) = 1; // N2
    CatRecombTable(1,0) = -1; CatRecombTable(1,1) = 1; // N

  } else if (gas_model == "air_5"){
    CatRecombTable(0,0) = -1; CatRecombTable(0,1) = 0; // N
    CatRecombTable(1,0) = -1; CatRecombTable(1,1) = 1; // O
    CatRecombTable(2,0) =  0; CatRecombTable(2,1) = 4; // NO
    CatRecombTable(3,0) =  1; CatRecombTable(3,1) = 0; // N2
    CatRecombTable(4,0) =  1; CatRecombTable(4,1) = 1; // O2

  } else if (gas_model == "air_6") {
    CatRecombTable(0,0) = -1; CatRecombTable(0,1) = 0; // N
    CatRecombTable(1,0) = -1; CatRecombTable(1,1) = 1; // O
    CatRecombTable(2,0) =  0; CatRecombTable(2,1) = 4; // NO
    CatRecombTable(3,0) =  1; CatRecombTable(3,1) = 0; // N2
    CatRecombTable(4,0) =  1; CatRecombTable(4,1) = 1; // O2
    CatRecombTable(5,0) =  0; CatRecombTable(5,1) = 4; // Ar

  } else {
    if (config->GetCatalytic())
      SU2_MPI::Error("Catalytic wall recombination not implemented for specified Mutation gas model.", CURRENT_FUNCTION);
  }

}

CMutationTCLib::~CMutationTCLib(){}

void CMutationTCLib::SetTDStateRhosTTv(vector<su2double>& val_rhos, su2double val_temperature, su2double val_temperature_ve){

  temperatures[0] = val_temperature;
  temperatures[1] = val_temperature_ve;

  T   = temperatures[0];
  Tve = temperatures[1];

  rhos = val_rhos;

  Density = 0.0;
  for (iSpecies = 0; iSpecies < nSpecies; iSpecies++)
    Density += rhos[iSpecies];

  Pressure = ComputePressure();

  mix->setState(rhos.data(), temperatures.data(), 1);

}

vector<su2double>& CMutationTCLib::GetSpeciesMolarMass(){

   for(iSpecies = 0; iSpecies < nSpecies; iSpecies++) MolarMass[iSpecies] = 1000* mix->speciesMw(iSpecies); // x1000 to have Molar Mass in kg/kmol

   return MolarMass;
}

vector<su2double>& CMutationTCLib::GetSpeciesCvTraRot(){

   mix->getCvsMass(Cv_ks.data());

   for(iSpecies = 0; iSpecies < nSpecies; iSpecies++) Cvtrs[iSpecies] = Cv_ks[iSpecies];

   return Cvtrs;
}


vector<su2double>& CMutationTCLib::ComputeSpeciesCvVibEle(su2double val_T){

   mix->getCvsMass(Cv_ks.data());

   for(iSpecies = 0; iSpecies < nSpecies; iSpecies++) Cvves[iSpecies] = Cv_ks[nSpecies+iSpecies];

   return Cvves;
}

vector<su2double>& CMutationTCLib::ComputeMixtureEnergies(){

  SetTDStateRhosTTv(rhos, T, Tve);

  mix->mixtureEnergies(energies.data());

  return energies;
}

vector<su2double>& CMutationTCLib::ComputeSpeciesEve(su2double val_T, bool vibe_only){

  SetTDStateRhosTTv(rhos, T, val_T);

  mix->getEnergiesMass(es.data());

  for(iSpecies = 0; iSpecies < nSpecies; iSpecies++) eves[iSpecies] = es[nSpecies+iSpecies];

  return eves;
}

vector<su2double>& CMutationTCLib::ComputeNetProductionRates(bool implicit, const su2double *V, const su2double* eve,
                                               const su2double* cvve, const su2double* dTdU, const su2double* dTvedU,
                                               su2double **val_jacobian){

  mix->netProductionRates(ws.data());
  if (implicit) SourceJacobian(true, V, val_jacobian);

  return ws;
}

su2double CMutationTCLib::ComputeEveSourceTerm(){

  if (nEl && implicitSource) SetElectronTransferState(*mix, rhos.data(), temperatures.data());
  mix->energyTransferSource(omega_vec.data());

  omega = omega_vec[0];

  return omega;
}

void CMutationTCLib::GetEveSourceTermJacobian(const su2double* V, const su2double* eve, const su2double* cvve,
                                             const su2double* dTdU, const su2double* dTvedU,
                                             su2double** val_jacobian) {
  SourceJacobian(false, V, val_jacobian);
}

void CMutationTCLib::SourceJacobian(bool chemistry, const su2double* V, su2double** jacobian) {
  using su2gpu::nemo::rrho::Difference;

  // The two source calls each receive a cleared matrix. Mutation++ already
  // includes chemical energy transfer in energyTransferSource(), so the
  // species call must not add anything to the vibration/electronic row.
  const unsigned energy = nSpecies + nDim, vib = energy + 1;
  const unsigned first = chemistry ? 0 : vib, rows = chemistry ? nSpecies : 1;
  auto* state = sourceWork.data();
  auto* temps = state + nSpecies;
  auto* f1 = temps + 2;
  auto* f2 = f1 + nSpecies;
  auto* dSdT = f2 + nSpecies;
  auto* dSdTv = dSdT + nSpecies;
  auto* energy1 = dSdTv + nSpecies;
  auto* energy2 = energy1 + 2 * nSpecies;
  std::copy_n(rhos.data(), nSpecies, state);
  temps[0] = T;
  temps[1] = Tve;
  mix->getEnergiesMass(es.data());
  mix->getCvsMass(Cv_ks.data());
  su2double cvTr = 0., cvVe = 0., molarDensity = 0.;
  for (unsigned s = 0; s < nSpecies; ++s) {
    molarDensity += rhos[s] / MolarMass[s];
    cvTr += rhos[s] * Cv_ks[s];
  }

  // Differentiate the complete library sources at fixed (rho_s, T, Tv).
  // The molar scale also gives the electron an appropriate mass increment.
  // Perturb only the scratch state and leave the caller's rates intact.
  su2double transfer = 0.;
  bool needTransfer = !chemistry;
  const bool electrons = nEl && !chemistry;
  for (unsigned k = 0; k < nSpecies + 2u; ++k) {
    const auto x = state[k];
    const bool temperature = k >= nSpecies;
    const Difference diff(x, temperature ? x : molarDensity * MolarMass[k], temperature);
    if (diff.usesBase() && needTransfer) {
      if (electrons)
        SetElectronTransferState(*mix, rhos.data(), temperatures.data());
      else
        mix->setState(rhos.data(), temperatures.data(), 1);
      mix->energyTransferSource(&transfer);
      needTransfer = false;
    }
    const auto sample = [&](int point, su2double* values) {
      state[k] = diff.point(point);
      // Refresh both perturbed electron states and the first return to the
      // original electron density. The remaining rho columns leave ne fixed.
      if (electrons && (k == 0 || (k == 1 && point == 1)))
        SetElectronTransferState(*mix, state, temps);
      else
        mix->setState(state, temps, 1);
      if (k == nSpecies + 1u) mix->getEnergiesMass(point == 1 ? energy1 : energy2);
      if (chemistry)
        mix->netProductionRates(values);
      else
        mix->energyTransferSource(values);
    };
    sample(1, f1);
    sample(2, f2);
    state[k] = x;
    if (k == nSpecies + 1u) {
      // The library interpolates electronic energy moments separately.
      // Differentiate the actual tabulated energy used by solveEnergies.
      for (unsigned s = 0; s < nSpecies; ++s) {
        const auto j = nSpecies + s;
        cvVe += rhos[s] * diff.slope(es[j], energy1[j], energy2[j]);
      }
    }
    for (unsigned i = 0; i < rows; ++i) {
      const auto slope = diff.slope(chemistry ? ws[i] : transfer, f1[i], f2[i]);
      if (!temperature)
        jacobian[first + i][k] += slope;
      else
        (k == nSpecies ? dSdT : dSdTv)[i] = slope;
    }
  }

  mix->setState(rhos.data(), temperatures.data(), 1);
  su2double speed2 = 0.;
  const auto* velocity = V + nSpecies + 2;
  for (unsigned d = 0; d < nDim; ++d) speed2 += velocity[d] * velocity[d];

  // Chain the two temperature derivatives through the actual energy
  // inversion, independently of the approximate inviscid flux derivatives.
  // ChemNonEqTTv includes electron translation in both energy pools.
  for (unsigned i = 0; i < rows; ++i) {
    auto* row = jacobian[first + i];
    const auto a = dSdT[i] / cvTr;
    const auto b = cvVe > 0. ? dSdTv[i] / cvVe : 0.;
    for (unsigned s = 0; s < nSpecies; ++s)
      row[s] += a * (0.5 * speed2 - (es[s] - es[nSpecies + s])) - b * es[nSpecies + s];
    for (unsigned d = 0; d < nDim; ++d) row[nSpecies + d] -= a * velocity[d];
    row[energy] += a;
    row[vib] += b - a;
  }
}

vector<su2double>& CMutationTCLib::ComputeSpeciesEnthalpy(su2double val_T, su2double val_Tve, su2double *val_eves){

  mix->getEnthalpiesMass(hs.data());

  return hs;
}

vector<su2double>& CMutationTCLib::GetDiffusionCoeff(){

  mix->averageDiffusionCoeffs(DiffusionCoeff.data());

  return DiffusionCoeff;
}

su2double CMutationTCLib::GetViscosity(){

  Mu = mix->viscosity();

  return Mu;
}

vector<su2double>& CMutationTCLib::GetThermalConductivities(){

  mix->frozenThermalConductivityVector(ThermalConductivities.data());

  return ThermalConductivities;
}

vector<su2double>& CMutationTCLib::ComputeTemperatures(vector<su2double>& val_rhos, su2double rhoE, su2double rhoEve, su2double rhoEvel, su2double Tve_old){

  rhos = val_rhos;

  energies[0] = rhoE - rhoEvel;
  energies[1] = rhoEve;

  mix->setState(rhos.data(), energies.data(), 0);

  mix->getTemperatures(temperatures.data());

  T   = temperatures[0];
  Tve = temperatures[1];

  return temperatures;
}

vector<su2double>& CMutationTCLib::GetRefTemperature() {

  Tref = mix->standardStateT();

  for (iSpecies = 0; iSpecies < nSpecies; iSpecies++) Ref_Temperature[iSpecies] = Tref;

  return Ref_Temperature;
}

vector<su2double>& CMutationTCLib::GetSpeciesFormationEnthalpy() {

   vector<su2double> hf_RT; hf_RT.resize(nSpecies,0.0);

   Tref = mix->standardStateT();

   mix->speciesHOverRT(Tref, Tref, Tref, Tref, Tref, NULL, NULL, NULL, NULL, NULL, hf_RT.data());

   for (iSpecies = 0; iSpecies < nSpecies; iSpecies++) Enthalpy_Formation[iSpecies] = hf_RT[iSpecies]*(RuSI*Tref*1000.0)/MolarMass[iSpecies];

   return Enthalpy_Formation;
}
#endif
