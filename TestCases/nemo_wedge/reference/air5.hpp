// SPDX-License-Identifier: LGPL-2.1-or-later
// Independent evaluation of the EQUATIONS used in this particular AIR-5 test.
// No calls to SU2. SI units throughout except explicitly marked rate-law inputs.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include "air5_data.hpp"

namespace air {
using Vec = std::array<double, 5>;
constexpr double Ru = 8314.4598, NA = 6.0221415e26;
constexpr double pi = 3.14159265358979323846, deg = pi / 180;
constexpr Vec molar{28.0134, 31.9988, 30.0061, 14.0067, 15.9994};
constexpr Vec theta{3395, 2239, 2817, 0, 0}, hf{0, 0, 3.e6, 3.36e7, 1.54e7};
constexpr Vec gas{Ru / molar[0], Ru / molar[1], Ru / molar[2], Ru / molar[3], Ru / molar[4]};
constexpr Vec cp{3.5 * gas[0], 3.5 * gas[1], 3.5 * gas[2], 2.5 * gas[3], 2.5 * gas[4]};
constexpr Vec inletY{.77, .23, 0, 0, 0};

enum class Physics { frozen, relaxation, full };
inline double dot(const Vec& a, const Vec& b) {
  double v = 0;
  for (int i = 0; i < 5; ++i) v += a[i] * b[i];
  return v;
}
inline double sq(double a) { return a * a; }
struct State {
  // Three independent mass fractions. Conserve the inlet O and N mass exactly.
  double p, phi, speed, tv, no, n, o;
  Vec composition() const { return {.77 - n - no * molar[3] / molar[2], .23 - o - no * molar[4] / molar[2], no, n, o}; }
  State operator+(const State& z) const {
    return {p + z.p, phi + z.phi, speed + z.speed, tv + z.tv, no + z.no, n + z.n, o + z.o};
  }
  State operator*(double a) const { return {p * a, phi * a, speed * a, tv * a, no * a, n * a, o * a}; }
};

inline double vibration(int i, double t) { return i < 3 ? gas[i] * theta[i] / std::expm1(theta[i] / t) : 0.; }
struct Modes {
  Vec vib{}, elec{};
  double energy = 0, cv = 0;
  Modes(const Vec& y, double tv) {
    for (int i = 0; i < 5; ++i) {
      vib[i] = vibration(i, tv);
      double z = 0, m = 0, m2 = 0;
      for (int j = 0; j < count[i]; ++j) {
        const double l = level[i][j], a = weight[i][j] * std::exp(-l / tv);
        z += a;
        m += a * l;
        m2 += a * l * l;
      }
      elec[i] = gas[i] * m / z;
      energy += y[i] * (vib[i] + elec[i]);
      // Translationally frozen composition, derivatives of vibrational and
      // electronic energies from oscillator and partition-function variance.
      cv += y[i] * (vib[i] * (theta[i] + vib[i] / gas[i]) + gas[i] * (m2 / z - sq(m / z))) / sq(tv);
    }
  }
};
constexpr double p_in = 20000, T_in = 3000, tv_in = 1800, M_in = 4;
inline const double R_in = dot(gas, inletY);
inline const double U_in = M_in * std::sqrt(1.4 * R_in * T_in);
inline const double H = dot(cp, inletY) * T_in + Modes(inletY, tv_in).energy + 0.5 * sq(U_in);
inline const State initial{p_in, 0, U_in, tv_in, 0, 0, 0};

struct Thermo {
  Vec y;
  Modes modes;
  double R, Cp, gamma, t, rho, a, mach, k, u;
  Thermo(const State& s) : y(s.composition()), modes(y, s.tv) {
    R = dot(y, gas);
    Cp = dot(y, cp);
    gamma = Cp / (Cp - R);
    t = (H - .5 * sq(s.speed) - dot(y, hf) - modes.energy) / Cp;
    rho = s.p / (R * t);
    a = std::sqrt(gamma * R * t);
    mach = s.speed / a;
    k = std::sqrt(sq(mach) - 1);
    u = s.speed * std::cos(s.phi);
    if (!(u > a && s.tv > 0 && t > 0 && s.p > 0 && std::isfinite(k)))
      throw std::domain_error("This reference requires a positive x-supersonic state");
  }
};

inline double smooth_rate_temperature(double t) { return 0.5 * (t + 800 + std::hypot(t - 800, 80.)); }
// Combine the 15 distinct third-body dissociation channels into three
// equivalent weighted collider sums, followed by the two exchange reactions.
inline Vec rates(const Thermo& s, double tv) {
  Vec c{};
  for (int i = 0; i < 5; ++i) c[i] = 1e-3 * s.rho * s.y[i] / molar[i];  // mol/cm^3
  const double cm = c[0] + c[1] + c[2], ca = c[3] + c[4];
  const double num = (ca + cm) * NA * 1e-3;  // particles/cm^3
  // Only rows 17 and 18 are reached for this test. Also handle the other
  // interpolation ranges in the SU2 AIR-5 table.
  const int e = static_cast<int>(std::floor(std::log10(num)));
  const int j = std::clamp(e - 14, 0, 4);
  const double f = e <= 14 ? 0. : (e >= 19 ? 1. : (num / std::pow(10., e) - 1) / 9);
  const double back = smooth_rate_temperature(s.t);
  const double diss = smooth_rate_temperature(std::sqrt(s.t * tv));
  const double b = 1.e4 / back;
  const Vec basis{1. / b, 1, std::log(b), b, b * b};
  const Vec k0{7.e21 * cm + 3.e22 * ca, 2.e21 * cm + 1.e22 * ca, 5.e15 * cm + 1.1e17 * ca, 6.4e17, 8.4e12};
  constexpr Vec exponent{-1.60, -1.50, 0, -1, 0}, activation{113200, 59500, 75500, 38400, 19450};
  const Vec react{c[0], c[1], c[2], c[0] * c[4], c[2] * c[4]};
  const Vec prod{sq(c[3]), sq(c[4]), c[3] * c[4], c[2] * c[3], c[1] * c[3]};
  Vec r{};
  for (int i = 0; i < 5; ++i) {
    double lnK = 0;
    for (int l = 0; l < 5; ++l) {
      const auto& table = equilibrium[i];
      lnK += basis[l] * ((1 - f) * table[j][l] + f * table[j + 1][l]);
    }
    const double front = i < 3 ? diss : back;
    const double kf = std::exp(exponent[i] * std::log(front) - activation[i] / front);
    const double kr = std::exp(exponent[i] * std::log(back) - activation[i] / back - lnK);
    r[i] = 1.e3 * k0[i] * (kf * react[i] - kr * prod[i]);
  }
  return {molar[0] * (-r[0] - r[3]), molar[1] * (-r[1] + r[4]), molar[2] * (-r[2] + r[3] - r[4]),
          molar[3] * (2 * r[0] + r[2] + r[3] + r[4]), molar[4] * (2 * r[1] + r[2] - r[3] - r[4])};
}

inline double vibrational_transfer(const Thermo& s) {
  struct Table {
    double a[3][5], b[3][5];
    Table() {
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 5; j++) {
          const double mu = 1 / (1 / molar[i] + 1 / molar[j]);
          a[i][j] = .00116 * std::sqrt(mu) * std::pow(theta[i], 4. / 3.);
          b[i][j] = .015 * std::pow(mu, .25);
        }
    }
  };
  static const Table pair;
  const double c = s.rho * s.R / Ru;
  const double x = 1 / std::cbrt(s.t), sigma = 7.5e-12 / sq(s.t);
  double result = 0;
  for (int i = 0; i < 3; ++i) {
    double freq = 0;
    for (int j = 0; j < 5; ++j) {
      const double chi = s.y[j] * gas[j] / s.R;
      freq += chi * std::exp(18.42 - pair.a[i][j] * (x - pair.b[i][j]));
    }
    const double mw = 101325. / (s.rho * s.R * s.t * freq);
    const double park = 1 / (NA * c * sigma * std::sqrt(8 * gas[i] * s.t / pi));
    result += s.rho * s.y[i] * (vibration(i, s.t) - s.modes.vib[i]) / (mw + park);
  }
  return result;
}

struct Source {
  Vec w{};
  double omega = 0, B = 0, dgamma = 0;
  State streamline{};  // x derivative on dy/dx = tan(phi), for composition and Tv
  Source(const State& q, const Thermo& s, Physics mode) {
    if (mode == Physics::frozen) return;
    if (mode == Physics::full) w = rates(s, q.tv);
    const double vt = vibrational_transfer(s), g = s.rho * s.u;
    omega = vt + dot(s.modes.vib, w);  // chemical contribution uses vibration only
    streamline.tv = (vt - dot(s.modes.elec, w)) / (g * s.modes.cv);
    streamline.no = w[2] / g;
    streamline.n = w[3] / g;
    streamline.o = w[4] / g;
    const double dcp = dot(cp, w) / g, dR = dot(gas, w) / g;
    B = ((dot(hf, w) + omega) / g + s.t * dcp) / (s.Cp * s.t) - dR / s.R;
    dgamma = (s.Cp * dR - s.R * dcp) / sq(s.Cp - s.R);
  }
};
}  // namespace air
