/*!
 * \file CNEMOEulerSolver_tests.cpp
 * \brief Unit tests for the NEMO Euler solver.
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

#include "catch.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include "../../../SU2_CFD/include/fluid/CSU2TCLib.hpp"
#include "../../../SU2_CFD/include/numerics/NEMO/NEMO_limiter_regularization.hpp"
#include "../../../SU2_CFD/include/numerics/NEMO/NEMO_species_limiter.hpp"
#include "../../../SU2_CFD/include/numerics/NEMO/NEMO_diffusion.hpp"
#include "../../../SU2_CFD/include/solvers/CNEMOEulerSolver.hpp"

TEST_CASE("NEMO regularization acts only on weak one-sided slopes", "[NEMO][Solver][Limiter]") {
  using su2nemo::RegularizeSlope;
  constexpr double phi = 0.125;
  const double width = std::cbrt(std::numeric_limits<double>::epsilon());
  for (double v : {1.0e-6, 1.0, 3.1e3, 1.3e7}) {
    CAPTURE(v);
    for (double sign : {-1., 1.}) {
      const double h = sign * width * v;
      // Strong variation in either input must retain the original limiter, including at extrema.
      CHECK(RegularizeSlope(phi, 0., 2.*h, v, 1200., false) == phi);
      CHECK(RegularizeSlope(phi, 2.*h, 0., v, 1200., false) == phi);
      CHECK(RegularizeSlope(phi, .5*h, .2*h, v, 1200., false) == Approx(.5*(1.+phi)));
    }
  }
  // The large-enthalpy, almost flat positive projection from the AIR-5 wall stencil.
  CHECK(RegularizeSlope(2.1782e-4, 0., 7.1386e-7, 13267987.8248, 2000., false) == Approx(1.).margin(1e-14));
  CHECK(RegularizeSlope(phi, 0., 0., 0., 1200., false) == phi);
  CHECK(RegularizeSlope(phi, 0., .5*width*1200., 0., 1200., true) == Approx(.5*(1.+phi)));
}

TEST_CASE("NEMO under-relaxation limits species and total-energy updates", "[NEMO][Solver]") {
  const unsigned short nSpecies = 2;
  const unsigned short nVar = 6;
  /*--- Two species, two momentum components, total energy, and vibrational energy. ---*/
  const su2double solution[nVar] = {0.75, 0.25, 1.0, 1.0, 10.0, 2.0};
  const su2double allowableRatio = 0.2;

  const struct {
    const char* name;
    su2double update[nVar];
    su2double expected;
  } cases[] = {
      {"zero update", {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, 1.0},
      {"small energy update", {0.0, 0.0, 0.0, 0.0, 1.0, 0.0}, 1.0},
      {"positive energy excess", {0.0, 0.0, 0.0, 0.0, 8.0, 0.0}, 0.25},
      {"negative energy excess", {0.0, 0.0, 0.0, 0.0, -8.0, 0.0}, 0.25},
      {"opposing species updates", {0.4, -0.4, 0.0, 0.0, 0.0, 0.0}, 0.25},
      {"species sets the tighter limit", {0.8, -0.8, 0.0, 0.0, 8.0, 0.0}, 0.125},
      {"energy sets the tighter limit", {0.2, -0.2, 0.0, 0.0, 8.0, 0.0}, 0.25},
      {"momentum and vibrational energy are not limited", {0.0, 0.0, 100.0, -100.0, 0.0, 100.0}, 1.0},
      {"tiny factor cancels the update", {0.0, 0.0, 0.0, 0.0, 1e12, 0.0}, 0.0},
  };

  for (const auto& test : cases) {
    CAPTURE(test.name);
    const su2double factor =
        CNEMOEulerSolver::ComputeUnderRelaxationFactor(nSpecies, nVar, solution, test.update, allowableRatio);
    CHECK(factor == Approx(test.expected).margin(1e-12));
  }
}


TEST_CASE("AIR-5 MUSCL preserves zero species, positivity and mixture density", "[NEMO][Solver][Positivity]") {
  using su2nemo::LimitAir5;
  using su2nemo::SpeciesFace;
  for (const unsigned rho : {10u, 11u}) {
    CAPTURE(rho);
    double node[16] = {.75, .25, 0., 0., 0.};
    node[rho] = 1.;
    double face[16] = {.6875, .3125, 0., 0., 0., 3400., 2100., 4300.};
    face[rho] = 1.;
    // A linear composition profile, exactly at the join for species 1.
    CHECK(LimitAir5(node, face, rho) == SpeciesFace::Unchanged);
    CHECK(face[0] == .6875);
    CHECK(face[1] == .3125);
    face[0] = 2.;
    face[1] = -.2;
    face[2] = .1;
    face[3] = -.3;
    face[4] = 1.e-19;
    face[rho] = 1.6;
    REQUIRE(LimitAir5(node, face, rho) == SpeciesFace::Limited);
    CHECK(face[0] > 0.);
    CHECK(face[1] > 0.);
    CHECK(face[0] + face[1] == Approx(1.6).epsilon(1.e-14));
    for (int s = 2; s < 5; ++s) CHECK(face[s] == 0.);
    CHECK(face[5] == 3400.);
    CHECK(face[6] == 2100.);
    CHECK(face[7] == 4300.);
    CHECK(face[rho] == 1.6);
    face[rho] = 0.;
    CHECK(LimitAir5(node, face, rho) == SpeciesFace::Invalid);
  }
}

TEST_CASE("AIR-5 MUSCL bounds trace components without flattening all species", "[NEMO][Solver][Positivity]") {
  for (const double scale : {1.e-15, 1.e-3, 1., 1.e4}) {
    for (int k = -20; k <= 20; ++k) {
      const double node[] = {.7*scale, .2*scale, .1*scale, 1.e-20*scale, 0., scale};
      double face[] = {.75*scale, .15*scale, .1*scale, k*scale, -k*scale, scale};
      REQUIRE(su2nemo::LimitAir5(node, face, 5) == su2nemo::SpeciesFace::Limited);
      double sum = 0.;
      for (int s = 0; s < 5; ++s) {
        sum += face[s];
        REQUIRE(face[s] >= 0.);
      }
      CHECK(sum / scale == Approx(1.).epsilon(1.e-14));
      CHECK(face[0] / scale == Approx(.75).epsilon(1.e-14));
      CHECK(face[3] > 0.);
      CHECK(face[3] < 2.e-20 * scale);
      CHECK(face[4] == 0.);
    }
  }
}

TEST_CASE("NEMO MUSCL limits each mixture without altering temperatures", "[NEMO][Solver][Positivity]") {
  for (const unsigned count : {1u, 2u, 5u, 7u, 8u, 11u}) {
    for (const unsigned dim : {2u, 3u}) {
      CAPTURE(count, dim);
      const auto rho = count + dim + 3;
      double node[20]{}, face[20]{};
      node[0] = node[rho] = 0.125;
      face[0] = 1.;
      face[count] = 6000.;
      face[count + 1] = 2800.;
      face[rho] = 0.25;
      for (unsigned s = 1; s < count; ++s) face[s] = (s % 2) ? -.1 : .2;
      REQUIRE(su2nemo::LimitSpecies(node, face, rho, count) == su2nemo::SpeciesFace::Limited);
      CHECK(face[0] == Approx(face[rho]));
      for (unsigned s = 1; s < count; ++s) CHECK(face[s] == 0.);
      CHECK(face[count] == 6000.);
      CHECK(face[count + 1] == 2800.);
    }
  }
}

TEST_CASE("Ionized NEMO face pressure derivatives do not depend on the previous state", "[NEMO][Ionization]") {
  std::stringstream options;
  options << "SOLVER= NEMO_EULER\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
          << "GAS_MODEL= AIR-7\nGAS_COMPOSITION= (5e-13,.767,.23,.001,.001,.000999999999,5e-13)\n";
  CConfig config(options, SU2_COMPONENT::SU2_CFD, false);
  CSU2TCLib gas(&config, 2, false);
  constexpr unsigned ns = 7, nv = ns + 4;
  std::array<su2double, nv + 6> left{{1.e-9, .06, .02, .001, .01, .005, .004, 4100., 3700., 800., 5.}};
  left[nv + 4] = 70.;
  left[nv + 5] = 15.;
  auto right = left;
  right[0] *= 2.;
  right[ns + 1] *= 1.5;
  std::array<su2double, nv> first{}, other{}, again{};
  other.fill(-17.);
  again.fill(29.);
  gas.ComputeFacePressureDerivatives(left.data(), first.data());
  gas.ComputeFacePressureDerivatives(right.data(), other.data());
  gas.ComputeFacePressureDerivatives(left.data(), again.data());
  for (unsigned j = 0; j < nv; ++j) {
    CAPTURE(j);
    CHECK(std::isfinite(first[j]));
    CHECK(std::isfinite(other[j]));
    CHECK(again[j] == first[j]);
  }
  // dP/d(rhoEve) + dP/d(rhoE) is proportional to the current electron density.
  const auto delta = first[nv - 1] + first[nv - 2];
  CHECK(delta > 0.);
  CHECK(other[nv - 1] + other[nv - 2] == Approx(2. * delta));
  CHECK(other[0] != first[0]);
}

TEST_CASE("Neutral NEMO pressure derivatives allow zero vibrational heat capacity", "[NEMO][Ionization]") {
  std::stringstream options;
  options << "SOLVER= NEMO_EULER\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
          << "GAS_MODEL= ARGON\nGAS_COMPOSITION= (1.0)\nFROZEN_MIXTURE= YES\n";
  CConfig config(options, SU2_COMPONENT::SU2_CFD, false);
  CSU2TCLib gas(&config, 2, false);
  const std::array<su2double, 11> state{{.1, 1300., 1300., 800., 5., 0., .1, 0., 0., 31., 0.}};
  std::array<su2double, 5> dp{};
  gas.ComputeFacePressureDerivatives(state.data(), dp.data());
  for (auto value : dp) CHECK(std::isfinite(value));
  CHECK(dp[4] == -dp[3]);
}

TEST_CASE("NEMO species diffusion on a skew face with variable density", "[NEMO][Diffusion]") {
  // rho = 2 + .2 y, Y0 = .25 + .02 x + .1 y, Y1 = 1 - Y0.
  // The two dual centers are (0,0) and (1,0), normal times area is (1,.5).
  // J0 = rho * (Y1 D0 + Y0 D1) grad(Y0) dot n, including the correction velocity.
  constexpr double exact = 2.0 * (.74 * .01 + .26 * .02) * (.02 + .5 * .1);
  for (bool gg : {false, true}) {
    for (bool legacy : {false, true}) {
      CAPTURE(gg, legacy);
      std::stringstream options;
      options << "SOLVER= NEMO_NAVIER_STOKES\nFLUID_MODEL= SU2_NONEQ\nTIME_DISCRE_FLOW= EULER_EXPLICIT\n"
              << "GAS_MODEL= N2\nGAS_COMPOSITION= (.88,.12)\nNUM_METHOD_GRAD= "
              << (gg ? "GREEN_GAUSS" : "WEIGHTED_LEAST_SQUARES") << "\n";
      if (legacy) options << "NEMO_LEGACY_SPECIES_GRADIENT= YES\n";
      CConfig config(options, SU2_COMPONENT::SU2_CFD, false);
      constexpr unsigned np = 12;
      su2double v[2][np]{}, grad[2][np * 2]{}, x[2][2]{{0.,0.},{1.,0.}};
      su2double normal[2]{1.,.5}, diffusion[2]{.01,.02}, eve[2]{15000.,5000.}, cv[2]{};
      for (unsigned i = 0; i < 2; ++i) {
        const double y = .25 + .02 * i;
        v[i][0] = 2. * y;
        v[i][1] = 2. * (1. - y);
        v[i][2] = 3000.;
        v[i][3] = 2000.;
        v[i][7] = 2.;
        grad[i][0] = gg ? .02 : .04;
        grad[i][1] = gg ? .1 : .2 + .2 * y;
        grad[i][2] = -grad[i][0];
        grad[i][3] = gg ? -.1 : -.2 + .2 * (1. - y);
        grad[i][15] = .2;
      }
      auto verify = [&](CNumerics& flux, double expected) {
        flux.SetCoord(x[0], x[1]);
        flux.SetNormal(normal);
        flux.SetPrimitive(v[0], v[1]);
        flux.SetPrimVarGradient({grad[0], 2}, {grad[1], 2});
        flux.SetEve(eve, eve);
        flux.SetCvve(cv, cv);
        flux.SetDiffusionCoeff(diffusion, diffusion);
        flux.SetLaminarViscosity(0., 0.);
        flux.SetEddyViscosity(0., 0.);
        flux.SetThermalConductivity(0., 0.);
        flux.SetThermalConductivity_ve(0., 0.);
        const auto result = flux.ComputeResidual(&config);
        CHECK(result[0] == Approx(expected).epsilon(1.e-12));
        CHECK(result[0] + result[1] == Approx(0.).margin(1.e-14));
        CHECK(result[5] == Approx(expected * 10000.).epsilon(1.e-12));
      };
      CAvgGradCorrected_NEMO fine(2, 6, np, np, &config);
      CAvgGrad_NEMO coarse(2, 6, np, np, &config);
      verify(fine, gg && legacy ? .0013264 : exact);
      verify(coarse, gg && legacy ? .0010744 : exact);
    }
  }
}
