/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#include "catch.hpp"
#include "../../../TestCases/nemo_wedge/reference/march.hpp"
#include "../../../SU2_CFD/include/fluid/CSU2TCLib.hpp"
#include <sstream>

namespace {
// Keep the direction of the comparison explicit: SU2 sees states generated
// by the reference. The standalone executable never calls CSU2TCLib.
void CheckWedgeState(CSU2TCLib& gas, const air::State& q) {
  const air::Thermo s(q);
  const air::Source src(q, s, air::Physics::full);
  std::vector<double> partial(5);
  for (int i = 0; i < 5; ++i) partial[i] = s.y[i] * s.rho;
  gas.SetTDStateRhosTTv(partial, s.t, q.tv);
  const auto same = [](double actual, double expected) {
    REQUIRE(std::isfinite(actual));
    REQUIRE(std::isfinite(expected));
    REQUIRE(std::abs(actual - expected) < 1.e-10 * std::max(1., std::abs(expected)));
  };
  CAPTURE(s.t, q.tv, q.p);
  same(gas.ComputeMixtureEnergies()[1], s.modes.energy);
  same(gas.ComputePressure(), q.p);
  same(gas.ComputeSoundSpeed(), s.a);
  const auto& eve = gas.ComputeSpeciesEve(q.tv);
  const double primitive[15] = {partial[0],
                                partial[1],
                                partial[2],
                                partial[3],
                                partial[4],
                                s.t,
                                q.tv,
                                s.u,
                                q.speed * std::sin(q.phi),
                                q.p,
                                s.rho,
                                air::H,
                                s.a,
                                gas.ComputerhoCvtr(),
                                gas.ComputerhoCvve()};
  const auto& rate = gas.ComputeNetProductionRates(false, primitive, eve.data(), nullptr, nullptr, nullptr, nullptr);
  for (int i = 0; i < 5; ++i) {
    CAPTURE(i);
    same(rate[i], src.w[i]);
  }
  same(gas.ComputeEveSourceTerm(), src.omega);
}
}  // namespace

TEST_CASE("AIR-5 thermochemistry on independently fitted wedge states", "[NEMO][WedgeReference]") {
  std::stringstream options;
  options << "SOLVER= NEMO_EULER\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
          << "GAS_MODEL= AIR-5\nGAS_COMPOSITION= (0.77,0.23,0,0,0)\nFROZEN_MIXTURE= NO\nVT_RESIDUAL_LIMITING= NO\n";
  CConfig cfg(options, SU2_COMPONENT::SU2_CFD, false);
  CSU2TCLib gas(&cfg, 2, false);
  wedge::Inflow up;
  CheckWedgeState(gas, up.q);
  for (int j = 0; j < 768; ++j) wedge::advance_uniform(up, .012 / 768, air::Physics::full);
  CheckWedgeState(gas, up.q);
  wedge::March flow(up, 16, air::Physics::full, 1.e-9, .32);
  flow.advance(.030);  // x = 42 mm, measured 30 mm from the corner.
  CheckWedgeState(gas, flow.l.up.q);
  for (const auto& q : flow.l.q) CheckWedgeState(gas, q);
}
