/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
// Only built for CUDA with enable-mpp. Mutation++ is used once to materialize
// the configured RRHO data. There are no CPU callbacks in a CFD iteration.
#include "../../include/fluid/CMutationTCLib.hpp"
#include "../../include/fluid/cuda/NEMOMutation.hpp"
#include <CoulombIntegrals.h>
#include <MillikanWhite.h>
#include <ParticleRRHO.h>
#include <RateLaws.h>
#include <Utilities.h>
#include <array>
#include <cstdlib>
#include <cmath>
#include <stdexcept>

namespace {
using namespace su2gpu::nemo;
using Particle = Mutation::Thermodynamics::ParticleRRHO;

std::vector<double> Factors(double t, const std::vector<Particle>& particles) {
  std::vector<double> f(3 * particles.size());
  for (size_t s = 0; s < particles.size(); ++s) {
    const auto& p = particles[s];
    for (int i = 0; i < p.nElectronicLevels(); ++i) {
      const auto& level = p.electronicEnergy(i);
      const double weight = level.first * std::exp(-level.second / t);
      f[3*s] += weight;
      f[3*s+1] += weight * level.second;
      f[3*s+2] += weight * level.second * level.second;
    }
  }
  return f;
}

// Reproduce the adaptive RRHO partition-sum grid used by Mutation++ (three
// interior probes, common split across species and moments). Tabulating the
// final energy instead would change both the energy and its heat capacity.
void ElectronicGrid(const std::vector<Particle>& particles, double lo, double hi,
                    const std::vector<double>& a, const std::vector<double>& b, std::vector<double>& rows) {
  double worst = 0.005, split = lo;
  for (int i = 1; i <= 3; ++i) {
    const double t = lo + (hi - lo) * (i * 0.25);
    const auto sample = Factors(t, particles);
    for (size_t k = 0; k < sample.size(); ++k) {
      const double approx = a[k] + (t-lo)/(hi-lo) * (b[k]-a[k]);
      const double error = std::abs(sample[k]) < 1.e-10 ? std::abs(approx) : std::abs(approx / sample[k] - 1.);
      if (error > worst) {
        worst = error;
        split = t;
      }
    }
  }
  if (split > lo && split < hi) {
    const auto middle = Factors(split, particles);
    ElectronicGrid(particles, lo, split, a, middle, rows);
    ElectronicGrid(particles, split, hi, middle, b, rows);
  } else {
    rows.push_back(hi);
    rows.insert(rows.end(), b.begin(), b.end());
  }
}

void Coulomb(MutationTable& m) {
  using namespace Mutation;
  using namespace Mutation::Transport;
  constexpr double grid[] = {.1, .2, .3, .4, .6, .8, 1., 2., 3., 4., 6., 8., 10., 20., 30., 40., 60.,
                             80., 100., 200., 300., 400., 600., 800., 1000., 10000.};
  static_assert(sizeof(grid)/sizeof(double) == MutationTable::knots && N_TABLE_TYPES == MutationTable::channels);
  const double t = 1000.;
  m.impactLength = QE*QE/(8.*PI*EPS0*KB);
  m.debyeSquared = 0.5*EPS0*KB/(QE*QE);
  const double b = m.impactLength/t;
  for (int k = 0; k < MutationTable::knots; ++k) {
    const double lambda = 2.*b*grid[k];
    DebyeHuckleEvaluator eval;
    eval.setDebyeLength(t, m.debyeSquared*t/(lambda*lambda));
    m.coulomb[k][0] = grid[k];
    for (int j = 0; j < N_TABLE_TYPES; ++j)
      m.coulomb[k][1+j] = eval(t, CoulombType(j))/(j < BST_ATT ? 4.*PI*b*b : 1.);
  }
}

void Rates(Mutation::Mixture& mix, MutationTable& m) {
  using namespace Mutation::Kinetics;
  if (mix.nReactions() > MutationTable::maxRates)
    throw std::invalid_argument("Too many Mutation++ reactions for the CUDA table.");
  int k = 0;
  for (const auto& source : mix.reactions()) {
    auto& r = m.reaction[k++];
    const auto* law = dynamic_cast<const Arrhenius*>(source.rateLaw());
    if (!law || source.reactants().size() > 3 || source.products().size() > 3)
      throw std::invalid_argument("CUDA Mutation++ requires Arrhenius reactions with up to three species per side.");
    r.lnA = law->getLnRate(0., 0.);
    r.power = law->n();
    r.activation = law->T();
    r.reversible = source.isReversible();
    r.thirdBody = source.isThirdbody();
    const auto type = source.type();
    r.electronImpact = type == IONIZATION_E || type == DISSOCIATION_E || type == ELECTRONIC_DETACHMENT_E ||
                       type == EXCITATION_E || type == ION_RECOMBINATION_E || type == RECOMBINATION_E ||
                       type == ELECTRONIC_ATTACHMENT_E;
    std::fill_n(r.reactant, 3, -1);
    std::fill_n(r.product, 3, -1);
    std::copy(source.reactants().begin(), source.reactants().end(), r.reactant);
    std::copy(source.products().begin(), source.products().end(), r.product);
    std::fill_n(r.efficiency, mix.nSpecies(), 1.);
    if (mix.hasElectrons()) r.efficiency[0] = 0.;
    for (auto pair : source.efficiencies()) r.efficiency[pair.first] = pair.second;
    r.forward = r.backward = RatePool::T;
    switch (source.type()) {
      case DISSOCIATION_M: r.forward = RatePool::Park; break;
      case RECOMBINATION_M: r.backward = RatePool::Park; break;
      case ASSOCIATIVE_IONIZATION: case ASSOCIATIVE_DETACHMENT:
      case ION_RECOMBINATION_E: case ELECTRONIC_DETACHMENT_M: r.backward = RatePool::Tv; break;
      case DISSOCIATIVE_RECOMBINATION: case DISSOCIATIVE_ATTACHMENT:
      case IONIZATION_E: case ELECTRONIC_ATTACHMENT_M: r.forward = RatePool::Tv; break;
      case DISSOCIATION_E: case RECOMBINATION_E: case ELECTRONIC_ATTACHMENT_E:
      case ELECTRONIC_DETACHMENT_E: case EXCITATION_E: r.forward = r.backward = RatePool::Tv; break;
      case EXCHANGE: case EXCITATION_M: case IONIZATION_M: case ION_RECOMBINATION_M: break;
      default: throw std::invalid_argument("Unknown Mutation++ reaction temperature selector.");
    }
  }
}

// For neutral species the collision integrals depend only on T. Store smooth
// local fits of eta_i, nD_ij and (when needed) A*, B*. All composition-dependent
// operations, including the Chapman-Enskog systems, run on the device.
std::vector<double> Sample(Mutation::Mixture& mix, double t, bool ce) {
  const double temp[] = {t, t};
  std::vector<double> rho(mix.nSpecies(), 1.);
  mix.setState(rho.data(), temp, 1);
  auto& db = mix.collisionDB();
  const int n = mix.nSpecies(), first = int(mix.hasElectrons()), pairs = n*(n+1)/2;
  // For charged pairs the integral is a function of the local Debye length.
  // A placeholder occupies its slot in the smooth one-temperature table.
  std::vector<double> data(n + (ce ? 3 : 1)*pairs + 4*first*n, 1.);
  auto charged = [&](int i) { return mix.species(i).charge() != 0; };
  const auto& eta = db.etai();
  for (int i = first; i < n; ++i) if (!charged(i)) data[i] = eta[i-first];
  auto insert = [&](const auto& values, int offset) {
    for (int i = first, k = 0; i < n; ++i)
      for (int j = i; j < n; ++j, ++k)
        if (!charged(i) || !charged(j)) data[offset + first*n + k] = values[k];
  };
  insert(db.nDij(), n);
  if (ce) {
    insert(db.Astij(), n+pairs);
    insert(db.Bstij(), n+2*pairs);
  }
  if (first) {
    auto ei = [&](const auto& values, int offset) {
      for (int i = 1; i < n; ++i) if (!charged(i)) data[offset+i] = values[i];
    };
    ei(db.Q11ei(), n);
    const int extra = n + (ce ? 3 : 1)*pairs;
    ei(db.Q12ei(), extra);
    ei(db.Q13ei(), extra+n);
    ei(db.Q14ei(), extra+2*n);
    ei(db.Q15ei(), extra+3*n);
  }
  return data;
}

void FitCollision(Mutation::Mixture& mix, bool ce, double lo, double hi, MutationStorage& storage, int depth = 0) {
  constexpr int n = MutationTable::polynomialSize;
  std::array<std::vector<double>, n> c;
  for (int j = 0; j < n; ++j) c[j] = Sample(mix, lo + (hi-lo) * j/(n-1), ce);
  const auto terms = c[0].size();
  for (int order = 1; order < n; ++order)
    for (int j = n-1; j >= order; --j)
      for (size_t i = 0; i < terms; ++i) c[j][i] = (c[j][i] - c[j-1][i]) / order;
  for (int k = 0; k < n-1; ++k) {
    const double x = k + 0.5;
    const auto sample = Sample(mix, lo + (hi-lo) * x/(n-1), ce);
    for (size_t i = 0; i < terms; ++i) {
      double value = c.back()[i];
      for (int j = n-2; j >= 0; --j) value = c[j][i] + (x-j) * value;
      if (!std::isfinite(sample[i]) || !std::isfinite(value))
        throw std::invalid_argument("Invalid collision data from Mutation++.");
      if (std::abs(value-sample[i]) > 2.e-12*std::max(1.e-26,std::abs(sample[i]))) {
        if (depth >= 30) throw std::invalid_argument("Cannot resolve Mutation++ collision integral discontinuity.");
        const double mid = (lo+hi)*0.5;
        FitCollision(mix, ce, lo, mid, storage, depth+1);
        FitCollision(mix, ce, mid, hi, storage, depth+1);
        return;
      }
    }
  }
  storage.table.terms = int(terms);
  storage.table.stride = 2 + n * int(terms);
  auto& rows = storage.collision;
  rows.push_back(lo);
  rows.push_back(hi);
  for (const auto& row : c) rows.insert(rows.end(), row.begin(), row.end());
  ++storage.table.nc;
}
}  // namespace


su2gpu::nemo::Gas CNEMOGasTableBuilder::Build(CMutationTCLib& model, MutationStorage& data, bool viscous) {
  using namespace Mutation::Utilities;
  Gas g{};
  data = {};
  auto& m = data.table;
  auto& mix = *model.mix;
  g.ns = mix.nSpecies();
  g.nr = int(mix.nReactions());
  Mutation::MixtureOptions options(model.gas_model);
  if (options.getThermodynamicDatabase() != "RRHO" || mix.nGas() != g.ns ||
      g.ns != model.nSpecies || g.ns > maxSpecies)
    throw std::invalid_argument("CUDA Mutation++ requires a matching RRHO species list.");
  g.ru = model.Ru;
  g.avogadro = Mutation::NA*1000.;
  g.pi = Mutation::PI;
  g.mutation = &m;
  m.ru = Mutation::RU*1000.;
  m.kb = Mutation::KB;
  m.park = std::sqrt(Mutation::PI*Mutation::KB/(8.*Mutation::NA));
  m.atm = Mutation::ONEATM;
  g.electrons = int(mix.hasElectrons());
  if (g.electrons) Coulomb(m);
  Rates(mix, m);
  IO::XmlDocument doc(databaseFileName("species.xml", "thermo"));
  std::vector<Particle> particles;
  const auto& cv = model.GetSpeciesCvTraRot();
  const auto& hf = model.GetSpeciesFormationEnthalpy();
  const double tref = mix.standardStateT();
  for (int i = 0; i < g.ns; ++i) {
    const auto entry = doc.root().findTagWithAttribute("species", "name", mix.speciesName(i));
    if (entry == doc.root().end()) throw std::invalid_argument("Missing RRHO species " + mix.speciesName(i));
    const auto rrho = entry->findTagWithAttribute("thermodynamics", "type", "RRHO");
    if (rrho == entry->end()) throw std::invalid_argument("Missing RRHO data for " + mix.speciesName(i));
    particles.emplace_back(*rrho);
    const auto& p = particles.back();
    auto& s = g.species[i];
    s.mass = 1000.*mix.speciesMw(i);
    s.index = i;
    s.electron = i < g.electrons;
    m.charge[i] = mix.species(i).charge();
    s.cvTR = cv[i];
    s.reference = tref;
    s.formation = hf[i];
    s.levels = p.nElectronicLevels();
    m.rotation[i] = s.electron ? 0. : s.cvTR * s.mass/m.ru - 1.5;
    m.modes[i] = p.nVibrationalLevels();
    if (m.modes[i] > MutationTable::maxModes) throw std::invalid_argument("Too many RRHO vibrational modes.");
    for (int k = 0; k < m.modes[i]; ++k) m.vibrators[i][k] = p.vibrationalEnergy(k);
    s.thetaV = m.vibrators[i][0];
    for (int k = 0; k < 2; ++k) g.transport.recombination[i][k] = model.CatRecombTable(i,k);
  }
  Mutation::Transfer::MillikanWhite mw(mix);
  for (int i = 0; i < mw.nVibrators(); ++i) {
    const auto& vib = mw[i];
    const int s = vib.index();
    m.sigma[s] = vib.omega();
    for (int j = g.electrons; j < g.ns; ++j) {
      g.species[s].mwA[j] = vib[j-g.electrons].a();
      g.species[s].mwB[j] = vib[j-g.electrons].b();
      m.mu[s][j] = vib[j-g.electrons].mu();
    }
  }

  auto first = Factors(50., particles);
  data.electronic.push_back(50.);
  data.electronic.insert(data.electronic.end(), first.begin(), first.end());
  ElectronicGrid(particles, 50., 50000., first, Factors(50000., particles), data.electronic);
  m.electronic = data.electronic.data();
  const int stride = 1 + 3*g.ns;
  m.ne = int(data.electronic.size())/stride;
  int row = 0;
  while (row+2 < m.ne && m.electronic[(row+1)*stride] < tref) ++row;
  const auto* a = m.electronic + row*stride;
  const double alpha = (tref - a[0])/(a[stride] - a[0]);
  mix.speciesHOverRT(tref, tref, tref, tref, tref, nullptr, nullptr, nullptr, nullptr, nullptr, m.shift);
  mix.speciesSTGOverRT(tref, m.gibbs);
  for (int i = 0; i < g.ns; ++i) {
    m.shift[i] *= tref;
    const int k = 1+3*i;
    const double z = a[k] + alpha*(a[k+stride]-a[k]);
    m.gibbs[i] += (2.5+m.rotation[i])*std::log(tref) - m.shift[i]/tref + (z > 0 ? std::log(z) : 0.);
    for (int j = 0; j < m.modes[i]; ++j) m.gibbs[i] -= std::log1p(-std::exp(-m.vibrators[i][j]/tref));
  }

  if (viscous || g.electrons) {
    const bool ce = model.Kind_TransCoeffModel == TRANSCOEFFMODEL::CHAPMANN_ENSKOG;
    if (viscous && !ce && model.Kind_TransCoeffModel != TRANSCOEFFMODEL::WILKE)
      throw std::invalid_argument("Mutation++ transport requires Wilke or Chapman-Enskog.");
    g.transport.method = ce ? TransportTable::Method::ChapmanEnskog : TransportTable::Method::Wilke;
    // Use a separate probe so tabulating transport never changes the live gas.
    options.setStateModel("ChemNonEqTTv");
    options.setMechanism("none");
    Mutation::Mixture probe(options);
    if (viscous) {
      // The reference CMutationTCLib::ComputeSpeciesEnthalpy reads the
      // initial mixture state in CNEMONumerics::GetViscousProjFlux.
      // Expose local thermodynamic enthalpies separately for comparison.
      const char* name = std::getenv("SU2_NEMO_MPP_FACE_ENTHALPY");
      const std::string mode = name ? name : "REFERENCE";
      if (mode != "REFERENCE" && mode != "LOCAL")
        throw std::invalid_argument("SU2_NEMO_MPP_FACE_ENTHALPY must be REFERENCE or LOCAL.");
      m.referenceEnthalpy = mode == "REFERENCE";
      std::array<double,2*maxSpecies> energy{};
      probe.getEnthalpiesMass(energy.data());
      std::copy_n(energy.begin(),g.ns,m.diffusionH);
    }
    for (int t = 50; t < 80000; ) {
      const int next = t + (t < 20000 ? 50 : 500);
      FitCollision(probe, ce, t, next, data);
      t = next;
    }
    m.collision = data.collision.data();
  }
  return g;
}
