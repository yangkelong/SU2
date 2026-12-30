/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#include "catch.hpp"
#include "cuda_nemo_points.hpp"
#include "../../../SU2_CFD/include/solvers/CSolver.hpp"
#include "../../../SU2_CFD/include/fluid/CSU2TCLib.hpp"
#ifdef HAVE_MPP
#include "../../../SU2_CFD/include/fluid/CMutationTCLib.hpp"
#include "../../../SU2_CFD/include/fluid/cuda/NEMOMutation.cuh"
#include "../../../SU2_CFD/include/numerics/NEMO/NEMO_sources.hpp"
#endif
#include <cstdio>
#include <iomanip>
#include <numeric>

namespace su2gpu::nemo::test {
namespace {
constexpr int dim = 3;

Point Reference(CNEMOGas& cpu, std::vector<double> rho, double t, double tv, double seed, bool frozen) {
  const int ns = rho.size(), en = ns + dim, p = en + 2;
  const double density = std::accumulate(rho.begin(), rho.end(), 0.0);
  cpu.SetTDStateRhosTTv(rho, t, tv);
  const auto energies = cpu.ComputeMixtureEnergies();
  Point ref{};
  std::copy(rho.begin(), rho.end(), ref.u);
  std::copy(rho.begin(), rho.end(), ref.v);
  const double speed[dim] = {1720., -71., 5.5};
  double speed2 = 0;
  for (int j = 0; j < dim; ++j) {
    ref.u[ns+j] = density * speed[j];
    ref.v[ns+2+j] = speed[j];
    speed2 += speed[j] * speed[j];
  }
  ref.u[en] = density * (energies[0] + 0.5 * speed2);
  ref.u[en+1] = density * energies[1];
  const auto temps = cpu.ComputeTemperatures(rho, ref.u[en], ref.u[en+1], 0.5 * density * speed2, seed);
  ref.v[ns] = temps[0];
  ref.v[ns+1] = temps[1];
  cpu.SetTDStateRhosTTv(rho, temps[0], temps[1]);
  ref.v[p] = cpu.ComputePressure();
  ref.v[p+1] = density;
  ref.v[p+2] = (ref.u[en] + ref.v[p]) / density;
  ref.v[p+3] = cpu.ComputeSoundSpeed();
  ref.v[p+4] = cpu.ComputerhoCvtr();
  ref.v[p+5] = cpu.ComputerhoCvve();
  const auto& eve = cpu.ComputeSpeciesEve(temps[1]);
  std::copy(eve.begin(), eve.end(), ref.eve);
  if (!frozen) {
    const auto& rates = cpu.ComputeNetProductionRates(false, ref.v, ref.eve, nullptr, nullptr, nullptr, nullptr);
    std::copy(rates.begin(), rates.end(), ref.ws);
  }
  ref.omega = cpu.ComputeEveSourceTerm();
  return ref;
}

double Error(double a, double b) {
  REQUIRE(std::isfinite(a));
  REQUIRE(std::isfinite(b));
  return std::abs(a - b) / std::max(1., std::abs(b));
}

void Compare(const std::string& model, bool frozen) {
  const bool air = model == "AIR-5";
  std::vector<double> mixture;
  if (air)
    mixture = {0.70, 0.20, 0.05, 0.03, 0.02};
  else if (model == "AIR-7")
    mixture = {1.e-7, 0.68, 0.20, 0.05, 0.03, 0.02, 0.0199999};
  else if (model == "N2")
    mixture = {0.666667, 0.333333};
  else
    mixture = {1.};
  std::stringstream options;
  options << "SOLVER= NEMO_EULER\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
          << "GAS_MODEL= " << model << "\nGAS_COMPOSITION= (";
  for (size_t i = 0; i < mixture.size(); ++i) options << (i ? ", " : "") << std::setprecision(16) << mixture[i];
  options << ")\nFROZEN_MIXTURE= " << (frozen ? "YES" : "NO") << "\n";
  CConfig config(options, SU2_COMPONENT::SU2_CFD, false);
  CSU2TCLib cpu(&config, dim, false);
  const Gas g = CNEMOGasTableBuilder::Build(cpu);
  const int ns = g.ns;
  std::vector<Point> host, device;
  for (double density : {2.e-6, 1.e-4, 8.5e-3, 0.1, 1.2}) {
    for (double t : {1200., 4200., 11000., 30000.}) {
      for (double tv : {750., 2400., 9600., 21000.}) {
        for (bool pure : {false, true}) {
          auto rho = mixture;
          // Low-temperature Ar has a nearly flat electronic partition function.
          if (ns == 1 && (tv < 9000 || pure)) continue;
          if (pure) {
            rho.assign(ns, 0.);
            rho[g.electrons] = 1.;
          }
          for (auto& s : rho) s *= density;
          const double seed = pure ? 0. : tv * 1.1;
          host.push_back(Reference(cpu, rho, t, tv, seed, frozen));
          Point input{};
          std::copy_n(host.back().u, ns + 5, input.u);
          input.v[ns+1] = seed;
          device.push_back(input);
        }
      }
    }
  }
  // Invalid states must not be silently accepted as equilibrated gas.
  device.push_back(device.front());
  device.back().u[0] = -1.;
  device.push_back(device.front());
  device.back().u[ns+4] = -1.;
  Evaluate(g, frozen, device.size(), device.data());
  REQUIRE_FALSE(device[host.size()].valid);
  REQUIRE_FALSE(device.back().valid);
  double thermo = 0, source = 0, balance = 0;
  for (size_t i = 0; i < host.size(); ++i) {
    CAPTURE(i, model, frozen);
    const auto& a = device[i];
    const auto& b = host[i];
    REQUIRE(a.valid);
    for (int j = 0; j < ns + 11; ++j) thermo = std::max(thermo, Error(a.v[j], b.v[j]));
    double sum = 0., norm = 0.;
    for (int j = 0; j < ns; ++j) {
      thermo = std::max(thermo, Error(a.eve[j], b.eve[j]));
      source = std::max(source, Error(a.ws[j], b.ws[j]));
      sum += a.ws[j];
      norm += std::abs(a.ws[j]);
      if (frozen) REQUIRE(a.ws[j] == 0.);
    }
    // The native NO+ molar mass is the neutral NO mass. Include the
    // electron in its own charge budget, not in the nuclear mass budget.
    if (ns == 7) {
      sum -= a.ws[0];
      const auto charge = a.ws[0] / g.species[0].mass - a.ws[6] / g.species[6].mass;
      balance = std::max(balance, std::abs(charge) / std::max(1., norm));
    }
    balance = std::max(balance, std::abs(sum) / std::max(1., norm));
    if (air) {
      // AIR-5 uses the order N2, O2, NO, N, O. Check each element separately.
      const double no = a.ws[2] / g.species[2].mass;
      const double nitrogen = a.ws[0] + a.ws[3] + no * g.species[3].mass;
      const double oxygen = a.ws[1] + a.ws[4] + no * g.species[4].mass;
      balance = std::max(balance, std::max(std::abs(nitrogen), std::abs(oxygen)) / std::max(1., norm));
    }
    source = std::max(source, Error(a.omega, b.omega));
  }
  std::printf("%s frozen=%d points=%zu thermo=%.6e source=%.6e balance=%.6e\n",
              model.c_str(), int(frozen), host.size(), thermo, source, balance);
  CHECK(thermo < 1.e-9);
  CHECK(source < 1.e-8);
  CHECK(balance < 1.e-12);
}
void CheckTransport(const std::string& model, const std::string& method, std::vector<double> mix) {
  std::stringstream options;
  options << "SOLVER= NEMO_NAVIER_STOKES\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
          << "GAS_MODEL= " << model << "\nTRANSPORT_COEFF_MODEL= " << method << "\nGAS_COMPOSITION= (";
  for (size_t i = 0; i < mix.size(); ++i) options << (i ? ", " : "") << std::setprecision(16) << mix[i];
  options << ")\n";
  CConfig config(options, SU2_COMPONENT::SU2_CFD, false);
  CSU2TCLib cpu(&config, dim, true);
  const Gas g = CNEMOGasTableBuilder::Build(cpu, true);
  std::vector<Point> points;
  for (double density : {1.e-6, 0.01, 1.})
    for (double t : {1000., 4700., 23000.})
      for (double tv : {1250., 6200., 10500.}) {
        if (g.ns == 1 && tv < 9000.) continue;
        auto rho = mix;
        for (double& r : rho) r *= density;
        const auto ref = Reference(cpu, rho, t, tv, tv, true);
        Point p{};
        std::copy_n(ref.u, g.ns + 5, p.u);
        p.v[g.ns + 1] = tv;
        points.push_back(p);
      }
  Evaluate(g, true, points.size(), points.data());
  double maxError = 0.;
  for (const auto& point : points) {
    CAPTURE(model, method);
    REQUIRE(point.valid);
    std::vector<double> rho(point.v, point.v + g.ns);
    cpu.SetTDStateRhosTTv(rho, point.v[g.ns], point.v[g.ns + 1]);
    cpu.ComputePressure();
    const auto diff = cpu.GetDiffusionCoeff();
    const auto mu = cpu.GetViscosity();
    const auto k = cpu.GetThermalConductivities();
    auto compare = [&](double actual, double expected) {
      REQUIRE(std::isfinite(actual));
      REQUIRE(std::isfinite(expected));
      maxError = std::max(maxError, fabs(actual - expected) / std::max(1.e-30, fabs(expected)));
    };
    compare(point.transport.mu, mu);
    compare(point.transport.ktr, k[0]);
    compare(point.transport.kve, k[1]);
    for (int s = 0; s < g.ns; ++s) compare(point.transport.diff[s], diff[s]);
  }
  std::printf("%s %s transport points=%zu rel=%.6e\n", model.c_str(), method.c_str(), points.size(), maxError);
  CAPTURE(model, method);
  CHECK(maxError < 2.e-10);
}
}  // namespace

// Explicit selection only. Ordinary CPU test runs must not initialize a CUDA device.
TEST_CASE("CUDA NEMO point thermochemistry vs CSU2TCLib", "[.cuda-nemo]") {
  for (const auto* model : {"N2", "AIR-5", "AIR-7", "ARGON"})
    for (bool frozen : {true, false}) Compare(model, frozen);
}
TEST_CASE("CUDA NEMO transport vs CSU2TCLib", "[.cuda-nemo][.cuda-nemo-transport]") {
  for (const auto* method : {"WILKE", "GUPTA-YOS", "SUTHERLAND"}) {
    CheckTransport("N2", method, {0.7, 0.3});
    CheckTransport("AIR-5", method, {0.7, 0.2, 0.05, 0.03, 0.02});
    if (std::string(method) == "GUPTA-YOS")
      CheckTransport("AIR-7", method, {1.e-7, 0.68, 0.2, 0.05, 0.03, 0.02, 0.0199999});
    if (std::string(method) != "GUPTA-YOS") CheckTransport("ARGON", method, {1.});
  }
}

#ifdef HAVE_MPP
// Independent reference uses the real library at each state, never an
// SU2_NONEQ composition permutation. This test can also run entirely on CPU.
namespace {
void CheckMutation(bool device, bool frozen, const std::string& method, const std::string& name = "air_5") {
  const bool air = name == "air_5";
  const bool co2 = name == "CO2_8";
  std::vector<double> charged{1.e-8,1.e-4,1.e-4,1.e-5,1.e-6,1.e-6,.012,.020,.01,.74,.21778799};
  if (air) charged = {0.03, 0.02, 0.05, 0.70, 0.2};
  if (co2) charged = {1.e-8,1.e-4,1.e-4,.09,.11,.02,.55,.22979999};
  const int ns = int(charged.size());
  std::vector<double> pure(ns, 0.);
  pure[ns-2] = co2 ? 1. : 0.77;
  pure[ns-1] = co2 ? 0. : 0.23;
  std::stringstream text;
  text << "SOLVER= NEMO_NAVIER_STOKES\nFLUID_MODEL= MUTATIONPP\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
       << "GAS_MODEL= " << name << "\nTRANSPORT_COEFF_MODEL= " << method
       << "\nIONIZATION= " << (air ? "NO" : "YES") << "\nGAS_COMPOSITION= (" << std::setprecision(16);
  for (int i = 0; i < ns; ++i) text << (i ? ", " : "") << charged[i];
  text << ")\nFROZEN_MIXTURE= " << (frozen ? "YES" : "NO") << '\n';
  CConfig cfg(text, SU2_COMPONENT::SU2_CFD, false);
  CMutationTCLib cpu(&cfg, dim);
  MutationStorage storage;
  const auto gas = CNEMOGasTableBuilder::Build(cpu, storage, true);
  REQUIRE(gas.ns == ns);
  REQUIRE(gas.mutation != nullptr);
  std::unique_ptr<Mutation::Mixture> neutralLimit;
  if (co2) {
    Mutation::MixtureOptions opt(name);
    opt.setMechanism("none");
    opt.setStateModel("ChemNonEqTTv");
    opt.setThermalConductivityAlgorithm(method == "WILKE" ? "Wilke" : "Chapmann-Enskog_LDLT");
    neutralLimit = std::make_unique<Mutation::Mixture>(opt);
  }
  REQUIRE((gas.nr == 0) == frozen);
  std::vector<Point> points, oracle;
  for (double density : {2.e-6, 0.008, 0.9})
    for (double t : {288., 723.15, 4500., 11619., 21500., 44000.})
      for (double tv : {670., 3141., 9210., 26890.})
        for (bool mixed : {false, true}) {
          std::vector<double> rho = mixed ? charged : pure;
          for (double& r : rho) r *= density;
          auto ref = Reference(cpu, rho, t, tv, tv, frozen);
          const auto dif = cpu.GetDiffusionCoeff();
          const auto k = cpu.GetThermalConductivities();
          ref.transport.mu = cpu.GetViscosity();
          ref.transport.ktr = k[0];
          ref.transport.kve = k[1];
          // At zero electron density the third-order electron term can be
          // 0/0 in Mutation++. Compare to the four heavy-particle terms for
          // all pure CO2 samples, including those with finite total k.
          if (co2 && !mixed) {
            REQUIRE(rho[0] == 0.);
            neutralLimit->setState(rho.data(), ref.v+ns, 1);
            ref.transport.ktr = neutralLimit->heavyThermalConductivity() +
                                neutralLimit->rotationalThermalConductivity();
            ref.transport.kve = neutralLimit->vibrationalThermalConductivity() +
                                neutralLimit->electronicThermalConductivity();
          }
          std::copy_n(dif.begin(), ns, ref.transport.diff);
          oracle.push_back(ref);
          Point input{};
          std::copy_n(ref.u, ns + 5, input.u);
          if (device) {
            input.v[ns+1] = 1.15 * tv;
          } else {
            std::copy_n(ref.v, ns+11, input.v);
            const rrho::Electronic e(gas, tv);
            for (int i = 0; i < ns; ++i) {
              const auto z = rrho::Modes(gas, i, tv, e);
              input.eve[i] = (z.ev + z.ee)*storage.table.ru/gas.species[i].mass;
            }
            input.omega = rrho::Sources(gas, input.v, frozen, input.ws);
            input.transport = rrho::Properties(gas, input.v);
            input.valid = true;
          }
          points.push_back(input);
        }
  if (device) Evaluate(gas, frozen, points.size(), points.data());
  double thermo = 0., source = 0., transport = 0., balance = 0.;
  for (size_t j = 0; j < points.size(); ++j) {
    CAPTURE(j, device, frozen, method);
    const auto& a = points[j];
    const auto& b = oracle[j];
    REQUIRE(a.valid);
    for (int i = 0; i < ns+11; ++i) thermo = std::max(thermo, Error(a.v[i], b.v[i]));
    auto check = [&](double u, double v) {
      REQUIRE(std::isfinite(u));
      REQUIRE(std::isfinite(v));
      transport = std::max(transport, std::abs(u-v)/std::max(1.e-30,std::abs(v)));
    };
    double norm = 0., mass = 0.;
    for (int i = 0; i < ns; ++i) {
      thermo = std::max(thermo, Error(a.eve[i], b.eve[i]));
      source = std::max(source, Error(a.ws[i], b.ws[i]));
      norm += std::abs(a.ws[i]);
      mass += a.ws[i];
      if (frozen) REQUIRE(a.ws[i] == 0.);
      check(a.transport.diff[i], b.transport.diff[i]);
    }
    balance = std::max(balance, std::abs(mass)/std::max(1.,norm));
    if (air) {
      const double no = a.ws[2]/gas.species[2].mass;
      const double nitrogen = a.ws[0] + a.ws[3] + no*gas.species[0].mass;
      const double oxygen = a.ws[1] + a.ws[4] + no*gas.species[1].mass;
      balance = std::max({balance, std::abs(nitrogen)/std::max(1.,norm), std::abs(oxygen)/std::max(1.,norm)});
    } else {
      double charge = 0., scale = 0.;
      for (int i = 0; i < ns; ++i) {
        const double q = storage.table.charge[i]*a.ws[i]/gas.species[i].mass;
        charge += q;
        scale += std::abs(q);
      }
      balance = std::max(balance, std::abs(charge)/std::max(1.,scale));
    }
    source = std::max(source, Error(a.omega, b.omega));
    check(a.transport.mu, b.transport.mu);
    check(a.transport.ktr, b.transport.ktr);
    check(a.transport.kve, b.transport.kve);
  }
  std::printf("Mutation++ device=%d %s %s frozen=%d n=%zu thermo=%.6e source=%.6e transport=%.6e balance=%.6e\n",
              device, name.c_str(), method.c_str(), frozen, points.size(), thermo, source, transport, balance);
  CAPTURE(device, method, frozen);
  CHECK(thermo < 1.e-8);
  CHECK(source < 1.e-8);
  CHECK(transport < 1.e-8);
  CHECK(balance < 1.e-12);
}

// Independently perturb conserved unknowns, keeping all the other components
// (including momenta and both energies) fixed. Mutation++ inverts both energy
// equations for each stencil sample. No primitive-variable chain rule from
// the solvers is used here.
std::vector<double> ConservativeDifferences(Mutation::Mixture& mix, const Point& base) {
  const int ns = mix.nSpecies(), nv = ns + dim + 2, en = nv - 2;
  std::vector<double> jac(nv * nv, 0.);
  double moles = 0.;
  for (int s = 0; s < ns; ++s) moles += base.u[s] / mix.speciesMw(s);
  const double density = std::accumulate(base.u, base.u + ns, 0.);
  for (int j = 0; j < nv; ++j) {
    // Keep comparable perturbations in molar density, even for electrons.
    const double scale = j < ns ? moles * mix.speciesMw(j) : (j < en ? density * 1000. : base.u[j]);
    const double h = (j < ns || j == en + 1 ? 1.e-5 : 1.e-4) * scale;
    const bool forward = j < ns && base.u[j] < 2 * h;
    // Fourth-order centred stencil, or one-sided for absent species.
    const int centre[] = {1, -8, 0, 8, -1}, right[] = {-25, 48, -36, 16, -3};
    for (int k = 0; k < 5; ++k) {
      const int weight = forward ? right[k] : centre[k];
      if (!weight) continue;
      std::vector<double> u(base.u, base.u + nv), src(nv, 0.);
      u[j] += (forward ? k : k - 2) * h;
      const double rho = std::accumulate(u.begin(), u.begin() + ns, 0.);
      const double mom2 = std::inner_product(u.begin() + ns, u.begin() + en, u.begin() + ns, 0.);
      const double energies[] = {u[en] - 0.5 * mom2 / rho, u[en + 1]};
      mix.setState(base.u, base.v + ns, 1);  // same Newton seed for each sample
      mix.setState(u.data(), energies, 0);
      mix.netProductionRates(src.data());
      mix.energyTransferSource(&src[nv - 1]);
      for (int i = 0; i < nv; ++i) jac[i * nv + j] += weight * src[i];
    }
    for (int i = 0; i < nv; ++i) jac[i * nv + j] /= 12 * h;
  }
  return jac;
}

// Every species column must lie in the null space of the mass and element
// balances. For air_11 the library's element matrix also includes charge.
double ColumnImbalance(const Mutation::Mixture& mix, const std::vector<double>& jac) {
  const int ns = mix.nSpecies(), nv = ns + dim + 2;
  double worst = 0.;
  for (int j = 0; j < nv; ++j) {
    for (int k = -1; k < mix.nElements(); ++k) {
      double sum = 0., norm = 0.;
      for (int i = 0; i < ns; ++i) {
        const double weight = k < 0 ? 1. : mix.elementMatrix()(i, k) / mix.speciesMw(i);
        const double term = weight * jac[i*nv+j];
        sum += term;
        norm += std::abs(term);
      }
      if (norm > 0.) worst = std::max(worst, std::abs(sum) / norm);
    }
  }
  return worst;
}

struct SourceError {
  double chemistry = 0., transfer = 0.;
};

// Compare each column separately so the large derivative with respect to
// electron density cannot mask momentum or energy errors. The two source
// blocks are in different units and must not share a scale.
SourceError JacobianError(const std::vector<double>& a, const std::vector<double>& b, int ns, bool frozen) {
  const int nv = ns + dim + 2;
  SourceError result;
  for (int j = 0; j < nv; ++j) {
    double norm = 0., err = 0.;
    for (int i = 0; i < nv; ++i) {
      const int k = i*nv+j;
      REQUIRE(std::isfinite(a[k]));
      REQUIRE(std::isfinite(b[k]));
      if (i < ns) {
        if (frozen) REQUIRE(a[k] == 0.);
        norm = std::max(norm, std::abs(b[k]));
        err = std::max(err, std::abs(a[k] - b[k]));
      } else if (i == nv - 1) {
        result.transfer = std::max(result.transfer, std::abs(a[k]-b[k]) / std::max(1., std::abs(b[k])));
      } else {
        REQUIRE(a[k] == 0.);  // no chemical momentum or total-energy source
      }
    }
    result.chemistry = std::max(result.chemistry, err / std::max(1.e-14, norm));
  }
  return result;
}

void CheckMutationJacobian(bool device, bool frozen, bool charged, bool zero) {
  CAPTURE(device, frozen, charged, zero);
  const std::string name = charged ? "air_11" : "air_5";
  Mutation::MixtureOptions opts(name);
  opts.setStateModel("ChemNonEqTTv");
  if (frozen) opts.setMechanism("none");
  Mutation::Mixture probe(opts);
  const int ns = probe.nSpecies(), nv = ns + dim + 2;
  std::vector<double> rho{.03,.02,.05,.70,.20};
  if (zero) rho = {0.,0.,0.,.77,.23};
  if (charged) {
    // e-, N+, O+, NO+, N2+, O2+, N, O, NO, N2, O2. Start charge neutral.
    rho = {.03,.01,.006,.004,.006,.004,.18,.09,.07,.47,.13};
    for (int i = 0; i < ns; ++i) rho[i] *= probe.speciesMw(i);
    const double total = std::accumulate(rho.begin(), rho.end(), 0.);
    for (auto& r : rho) r /= total;
  }
  std::stringstream text;
  text << "SOLVER= NEMO_EULER\nFLUID_MODEL= MUTATIONPP\nTIME_DISCRE_FLOW= EULER_IMPLICIT\n"
       << "VT_RESIDUAL_LIMITING= YES\nGAS_MODEL= " << name << "\nTRANSPORT_COEFF_MODEL= CHAPMANN-ENSKOG\nIONIZATION= "
       << (charged ? "YES" : "NO") << "\nGAS_COMPOSITION= (" << std::setprecision(16);
  for (int i = 0; i < ns; ++i) text << (i ? ", " : "") << rho[i];
  text << ")\nFROZEN_MIXTURE= " << (frozen ? "YES" : "NO") << '\n';
  CConfig cfg(text, SU2_COMPONENT::SU2_CFD, false);
  CMutationTCLib cpu(&cfg, dim);
  MutationStorage data;
  const auto gas = CNEMOGasTableBuilder::Build(cpu, data, false);
  REQUIRE(gas.ns == ns);
  for (auto& r : rho) r *= .032;
  const double t = charged ? 11351. : 7201., tv = charged ? 7721. : 4237.;
  const auto p = Reference(cpu, rho, t, tv, tv, frozen);
  const auto fd = ConservativeDifferences(probe, p);
  std::vector<double> jac(nv*nv, 0.), other(nv*nv, 0.), clipped(nv*nv, 0.);
  std::vector<double*> rows(nv);
  for (int i = 0; i < nv; ++i) rows[i] = jac.data() + i*nv;
  cpu.SetTDStateRhosTTv(rho, p.v[ns], p.v[ns+1]);
  if (!frozen) {
    const auto& rates = cpu.ComputeNetProductionRates(true, p.v, p.eve, nullptr, nullptr, nullptr, rows.data());
    for (int i = 0; i < ns; ++i) REQUIRE(Error(rates[i], p.ws[i]) < 1.e-12);
    for (int j = 0; j < nv; ++j) REQUIRE(rows.back()[j] == 0.);
  }
  REQUIRE(Error(cpu.ComputeEveSourceTerm(), p.omega) < 1.e-12);
  cpu.GetEveSourceTermJacobian(p.v, p.eve, nullptr, nullptr, nullptr, rows.data());
  // Both calls must leave the host mixture in the original state.
  REQUIRE(Error(cpu.ComputeEveSourceTerm(), p.omega) < 1.e-12);
  if (device) {
    Point q{};
    std::copy_n(p.u, nv, q.u);
    q.v[ns+1] = tv;
    Evaluate(gas, frozen, 1, &q, other.data());
    REQUIRE(q.valid);
    REQUIRE(Error(q.omega, p.omega) < 1.e-8);
    Evaluate(gas, frozen, 1, &q, clipped.data(), 1.);
    REQUIRE(q.valid);
  } else {
    rrho::SourceJacobian(gas, dim, p.v, p.eve, frozen, other.data());
    rrho::SourceJacobian(gas, dim, p.v, p.eve, frozen, clipped.data(), 1.);
  }
  REQUIRE(std::abs(p.omega) > 1.);
  if (!device) {
    // The two FV residual calls share one matrix. Check row clearing, the
    // single volume factor and the zero derivative beyond the VT cap.
    CSource_NEMO source(dim, nv, nv + 6, nv + 6, &cfg);
    source.SetPrimitive(p.v, nullptr);
    source.SetdTdU(nullptr, nullptr);
    source.SetdTvedU(nullptr, nullptr);
    source.SetEve(nullptr, nullptr);
    source.SetCvve(nullptr, nullptr);
    const double volume = 1.e4 / std::abs(p.omega);
    source.SetVolume(volume);
    if (!frozen) {
      const auto reaction = source.ComputeChemistry(&cfg);
      for (int i = 0; i < nv; ++i) {
        REQUIRE(Error(reaction[i], i < ns ? volume * p.ws[i] : 0.) < 1.e-12);
        for (int j = 0; j < nv; ++j)
          REQUIRE(Error(reaction.jacobian_i[i][j], i < ns ? volume * rows[i][j] : 0.) < 1.e-12);
      }
    }
    for (bool cap : {false, true}) {
      source.SetVolume(cap ? 1000. * volume : volume);
      const auto transfer = source.ComputeVibRelaxation(&cfg);
      REQUIRE(Error(transfer[nv-1], cap ? std::copysign(1.e6, p.omega) : volume * p.omega) < 1.e-12);
      for (int i = 0; i < nv; ++i)
        for (int j = 0; j < nv; ++j)
          REQUIRE(Error(transfer.jacobian_i[i][j], !cap && i == nv-1 ? volume * rows[i][j] : 0.) < 1.e-12);
    }
  }
  // Inlining the capped and uncapped paths can change floating-point
  // contraction in the species rows. All other rows must be exactly zero.
  for (int i = 0; i < ns*nv; ++i)
    REQUIRE(std::abs(clipped[i] - other[i]) <= 1.e-12 * std::max(1., std::abs(other[i])));
  for (int i = ns*nv; i < nv*nv; ++i) REQUIRE(clipped[i] == 0.);
  const auto host = JacobianError(jac, fd, ns, frozen);
  const auto table = JacobianError(other, fd, ns, frozen);
  const auto pair = JacobianError(other, jac, ns, frozen);
  const double balance = std::max(ColumnImbalance(probe, jac), ColumnImbalance(probe, other));
  std::printf("Mutation++ implicit device=%d %s frozen=%d zero=%d CPU/FD=(%.3e,%.3e) "
              "table/FD=(%.3e,%.3e) table/CPU=(%.3e,%.3e) balance=%.3e\n",
              device, name.c_str(), frozen, zero, host.chemistry, host.transfer, table.chemistry, table.transfer,
              pair.chemistry, pair.transfer, balance);
  CHECK(host.chemistry < 1.e-5);
  CHECK(host.transfer < 1.e-5);
  CHECK(table.chemistry < 1.e-5);
  CHECK(table.transfer < 1.e-5);
  CHECK(pair.chemistry < 1.e-6);
  CHECK(pair.transfer < 1.e-6);
  CHECK(balance < 1.e-7);
}

void MutationJacobianCases(bool device) {
  for (bool frozen : {false, true}) {
    CheckMutationJacobian(device, frozen, false, false);
    CheckMutationJacobian(device, frozen, false, true);
    CheckMutationJacobian(device, frozen, true, false);
  }
}
}  // namespace
TEST_CASE("NEMO implicit source matrices vs independent Mutation++ differences", "[.nemo-mutation-implicit-host]") {
  MutationJacobianCases(false);
}
TEST_CASE("CUDA NEMO implicit source matrices vs Mutation++", "[.cuda-nemo][.cuda-nemo-mutation-implicit]") {
  MutationJacobianCases(true);
}
TEST_CASE("NEMO tabulation vs Mutation++", "[.nemo-mutation-host]") {
  for (const auto* method : {"WILKE", "CHAPMANN-ENSKOG"})
    for (auto model : {"air_5", "air_11", "CO2_8"})
      for (bool frozen : {false, true})
        if (frozen || std::string(model) != "CO2_8") CheckMutation(false, frozen, method, model);
}
TEST_CASE("CUDA NEMO vs Mutation++", "[.cuda-nemo][.cuda-nemo-mutation]") {
  for (const auto* method : {"WILKE", "CHAPMANN-ENSKOG"})
    for (auto model : {"air_5", "air_11", "CO2_8"})
      for (bool frozen : {false, true})
        if (frozen || std::string(model) != "CO2_8") CheckMutation(true, frozen, method, model);
}
#endif

TEST_CASE("NEMO GPU and CPU limiters agree on identical primitive stencils", "[.cuda-nemo][.cuda-nemo-limiter]") {
  using Helper = LimiterHelpers<>;
  using Sample = LimiterStencil;
  constexpr unsigned n = Sample::n;
  for (const unsigned nd : {2u, 3u}) {
    const unsigned p = 5 + nd + 8;
    Sample s{};
    // Each point owns three directed edges and is a neighbor on three more.
    // Binary fractions include exact plateaus, jumps and near-constant states.
    for (unsigned i = 0; i < n; ++i) {
      s.offsets[i + 1] = 6 * (i+1);
      s.periodic[i] = i % 7 == 0 ? int(i) : -1;
      s.distance[i] = (i % 11) / 32.;
      for (unsigned j = 0; j < nd; ++j) s.x[i * nd + j] = ((i * (j+2) + 1) % 41) / 16.;
      for (unsigned j = 0; j < 3; ++j) {
        const unsigned step = 1 + j*j;
        const unsigned e = 3*i+j;
        s.edges[e] = {i, (i+step)%n, {}};
        s.neighbors[6*i+j] = int(e+1);
        s.neighbors[6*i+j+3] = -int(3*((i+n-step)%n)+j+1);
      }
      for (unsigned k = 0; k < p; ++k) {
        const unsigned a = p*i+k;
        const double scale = std::ldexp(1., k == 0 ? -40 : k == 1 ? -30 : int(k) - 9);
        const double state = k == 2 ? 0. : (100. + scale * ((i*i+7*k*i)%17));
        s.v[a] = state;
        s.bounds[2*a] = state - 5*scale;
        s.bounds[2*a+1] = state + scale;
        for (unsigned j = 0; j < nd; ++j)
          s.grad[a*nd+j] = k == 2 ? 0. : scale * (int((i + k * (j+1)) % 29)-14);
      }
    }
    for (unsigned k = 0; k < p; ++k) {
      double lo = s.v[k], hi = lo;
      for (unsigned i = 1; i < n; ++i) {
        lo = std::min(lo, s.v[i*p+k]);
        hi = std::max(hi, s.v[i*p+k]);
      }
      s.range[2*k] = -lo;
      s.range[2*k+1] = hi;
    }
    for (auto kind : {Slope::None, Slope::VanAlbada, Slope::Venkat, Slope::Wang, Slope::R3, Slope::R4,
                      Slope::R5, Slope::Sharp, Slope::Wall}) {
      for (double kappa : {0., 0.25, -0.5}) {
        for (double eps : {Helper::epsilon(), .000125}) {
          // Barth-Jespersen and Venkat share a formula, with different epsilons.
          if (eps != Helper::epsilon() && kind != Slope::Venkat) continue;
          Options opts{};
          opts.dim = nd;
          opts.limiter = kind;
          opts.kappa = kappa;
          opts.eps2 = eps;
          opts.limiterCoeff = .125;
          opts.distanceScale = .125;
          INFO("NEMO limiter " << int(kind) << " dim " << nd << " kappa " << kappa << " eps " << eps);
          EvaluateLimiter(opts, s);

          auto phi = [&](unsigned k, double proj, double delta) {
            if (kind == Slope::R3) return Helper::r3Function(proj, delta, eps);
            if (kind == Slope::R4) return Helper::r4Function(proj, delta, eps);
            if (kind == Slope::R5) return Helper::r5Function(proj, delta, eps);
            const double w = (s.range[2*k] + s.range[2*k+1]) * opts.limiterCoeff;
            const double e = kind == Slope::Wang ? std::max(Helper::epsilon(), w*w) : eps;
            return Helper::venkatFunction(proj, delta, e);
          };

          double point[n]{};
          if (kind != Slope::None && kind != Slope::VanAlbada) {
            for (unsigned i = 0; i < n; ++i) {
              point[i] = 2.;
              const bool geo = kind == Slope::Wall || kind == Slope::Sharp;
              const double factor = geo ? Helper::raisedSine(s.distance[i]/opts.distanceScale-1.) : 1.;
              for (unsigned k = 0; k < p; ++k) {
                const unsigned a = i*p+k;
                double vmin = s.periodic[i] < 0 ? s.v[a] : s.bounds[2*a];
                double vmax = s.periodic[i] < 0 ? s.v[a] : s.bounds[2*a+1];
                double pmin = 0., pmax = 0.;
                for (const auto& e : s.edges) {
                  if (i != e.left && i != e.right) continue;
                  const unsigned j = e.left == i ? e.right : e.left;
                  const double vj = s.v[j*p+k];
                  vmin = std::min(vmin, vj);
                  vmax = std::max(vmax, vj);
                  double dx[3];
                  for (unsigned t = 0; t < nd; ++t) dx[t] = .5 * (s.x[j*nd+t] - s.x[i*nd+t]);
                  const double z = Helper::reconstructionIncrement(nd, dx, s.grad+a*nd, s.v[a], vj, kappa);
                  pmin = std::min(pmin, z);
                  pmax = std::max(pmax, z);
                }
                const double expected = factor * std::min(phi(k, pmin, vmin-s.v[a]), phi(k, pmax, vmax-s.v[a]));
                REQUIRE(std::abs(s.component[a]-expected) <= 2.e-13);
                point[i] = std::min(point[i], expected);
              }
              REQUIRE(std::abs(s.minimum[i]-point[i]) <= 2.e-13);
            }
          }
          for (unsigned idx = 0; idx < Sample::m; ++idx) {
            const unsigned i = s.edges[idx].left, j = s.edges[idx].right;
            double expected = std::min(point[i], point[j]);
            if (kind == Slope::None) expected = 1.;
            if (kind == Slope::VanAlbada) {
              expected = 2.;
              for (unsigned k = 0; k < p; ++k) {
                const double delta = s.v[j*p+k] - s.v[i*p+k];
                for (auto t : {i, j}) {
                  double z = 0.;
                  for (unsigned l = 0; l < nd; ++l)
                    z += s.grad[(t*p+k)*nd+l] * (s.x[j*nd+l] - s.x[i*nd+l]);
                  z = .625 * Helper::umusclProjection(z, delta, kappa);
                  expected = std::min(expected, Helper::vanAlbadaFunction(z, delta, EPS));
                }
              }
            }
            REQUIRE(std::abs(s.edge[idx]-expected) <= 2.e-13);
          }
        }
      }
    }
  }
}

TEST_CASE("CUDA NEMO regularizes weak slopes without disabling resolved extrema", "[.cuda-nemo][.cuda-nemo-limiter]") {
  for (unsigned dim : {2u, 3u}) {
    const unsigned p = 5 + dim + 8, enthalpy = p - 4, sound = p - 3, velocity = 7;
    LimiterStencil s{};
    // An edge of length 2 gives the gradient itself as the half-edge projection.
    // Use zero neighbor jumps to isolate the response at a local extremum.
    for (unsigned i = 0; i < s.n; ++i) {
      s.periodic[i] = -1;
      s.offsets[i + 1] = i + 1;
      s.edges[i] = {i, (i + 1) % s.n, {}};
      s.neighbors[i] = int(i + 1);
      s.x[dim*i] = 2.*i;
      s.v[p*i + enthalpy] = 1.32679878248e7;
      s.v[p*i + sound] = 1200.;
    }
    s.grad[dim*enthalpy] = 7.1386e-7;
    s.grad[dim*velocity] = -1.e-7;
    s.grad[dim*(p+enthalpy)] = -1.e4;

    Options opts{};
    opts.dim = dim;
    opts.limiter = Slope::Venkat;
    opts.eps2 = LimiterHelpers<>::epsilon();  // Barth-Jespersen
    EvaluateLimiter(opts, s);
    const auto strong = s.component[p+enthalpy];
    REQUIRE(strong < 1.e-20);
    REQUIRE(s.component[enthalpy] < 1.e-3);
    REQUIRE(s.component[velocity] < .02);

    opts.regularizeLimiter = true;
    EvaluateLimiter(opts, s);
    CHECK(s.component[p+enthalpy] == strong);
    CHECK(s.component[enthalpy] == Approx(1.).margin(1.e-14));
    CHECK(s.component[velocity] > 1. - 1.e-9);
    CHECK(s.minimum[0] == s.component[velocity]);
    CHECK(s.edge[0] == strong);
  }
}

TEST_CASE("CUDA NEMO diffusion conserves species mass on a skew stencil", "[.cuda-nemo][.cuda-nemo-diffusion]") {
  // Manufactured rho and Y have simultaneous nonzero gradients. The
  // correction velocity gives J0 = rho (Y1 D0 + Y0 D1) grad(Y0) dot n.
  constexpr double exact = 2. * (.74 * .01 + .26 * .02) * (.02 + .5 * .1);
  constexpr double deltaCp = 8314./28. + 740. - 8314./32. - 600.;
  for (auto method : {Gradient::GreenGauss, Gradient::Weighted}) {
    const bool gg = method == Gradient::GreenGauss;
    for (bool corrected : {false, true}) {
      CAPTURE(gg, corrected);
      const auto out = EvaluateDiffusion(method, gg, corrected);
      CHECK(out.densityY == Approx(.2).epsilon(1.e-12));
      CHECK(out.speciesY == Approx(gg ? .1 : .25).epsilon(1.e-12));
      CHECK(out.flux[0] == Approx(exact).epsilon(1.e-12));
      CHECK(std::abs(out.flux[0] + out.flux[1]) < 1.e-16);
      CHECK(out.flux[4] == Approx(exact * (deltaCp * 3000. + 10000.)).epsilon(1.e-12));
      CHECK(out.flux[5] == Approx(exact * 10000.).epsilon(1.e-12));
      CHECK(out.temperatureBlock == Approx(-.5 * deltaCp * exact).epsilon(1.e-12));
      if (gg) {
        const auto legacy = EvaluateDiffusion(method, false, corrected);
        CHECK(legacy.flux[0] == Approx(corrected ? .0013264 : .0010744).epsilon(1.e-12));
      }
    }
  }
}
}  // namespace su2gpu::nemo::test
