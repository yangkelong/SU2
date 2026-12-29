// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include "air5.hpp"

namespace wedge {
using namespace air;
constexpr double turn = 10 * deg, top = .028;
inline const double wallSlope = std::tan(turn);
struct Inflow {
  State q = initial;
  double reach = top;  // y of the first C- characteristic from the top-left corner
  Inflow advance(double a, const Inflow& derivative) const {
    return {q + derivative.q * a, reach + a * derivative.reach};
  }
};

inline Inflow upstream_derivative(const State& q, const Thermo& s, const Source& src) {
  State slope = src.streamline;
  slope.p = -src.B * s.rho * sq(q.speed / s.k);
  slope.speed = -slope.p / (s.rho * q.speed);
  return {slope, -1 / s.k};
}

inline Inflow upstream(const Inflow& q, Physics mode) {
  const Thermo t(q.q);
  const Source src(q.q, t, mode);
  return upstream_derivative(q.q, t, src);
}

inline void advance_uniform(Inflow& q, double dx, Physics mode) {
  const auto a = upstream(q, mode);
  const auto b = upstream(q.advance(.5 * dx, a), mode);
  const auto c = upstream(q.advance(.5 * dx, b), mode);
  const auto d = upstream(q.advance(dx, c), mode);
  q = q.advance(dx / 6, a).advance(dx / 3, b).advance(dx / 3, c).advance(dx / 6, d);
}

// For a zero-thickness jump, all finite rates integrate to zero: composition and
// specific vibration-electronic energy are continuous. Thus Tv is continuous.
// Upstream flow is horizontal. beta is the global tangent angle in radians.
struct Jump {
  double beta, ratio, normalMach2, pressureRatio, gamma;
  State downstream;
  Jump(double b, const State& q, const Thermo& s) : beta(b), gamma(s.gamma), downstream(q) {
    normalMach2 = sq(s.mach * std::sin(b));
    if (!(normalMach2 > 1)) throw std::domain_error("No compressive shock");
    ratio = (gamma + 1) * normalMach2 / ((gamma - 1) * normalMach2 + 2);
    pressureRatio = 1 + 2 * gamma / (gamma + 1) * (normalMach2 - 1);
    downstream.phi = beta - std::atan(std::tan(beta) / ratio);
    downstream.speed = q.speed * std::hypot(std::cos(beta), std::sin(beta) / ratio);
    downstream.p = q.p * pressureRatio;
  }

  // Directional derivative of phi2 + A dp2 (A held fixed). Upstream mass
  // flux is constant, hence d log(M^2) = du/u - dp/p - d gamma/gamma.
  double compatibility(double A, const State& q, double db, double dp, double du, double dg) const {
    const double dm = normalMach2 * (2 * db / std::tan(beta) + du / q.speed - dp / q.p - dg / gamma);
    const double dr =
        dg / (gamma + 1) + dm / normalMach2 - (dg * normalMach2 + dm * (gamma - 1)) / (2 + (gamma - 1) * normalMach2);
    const double dP = 2 * gamma / (gamma + 1) * dm + 2 * (normalMach2 - 1) * dg / sq(gamma + 1);
    const double z = std::tan(beta) / ratio;
    const double dphi = db - z / (1 + z * z) * (db / (std::cos(beta) * std::sin(beta)) - dr);
    return dphi + A * (dp * pressureRatio + q.p * dP);
  }
};

inline double tip_angle(const State& q) {
  const Thermo s(q);
  double lo = std::asin(1 / s.mach) + 1e-9, hi = 55 * deg;
  if (Jump(hi, q, s).downstream.phi < turn) throw std::domain_error("Expected weak attached shock");
  for (int k = 0; k < 56; k++) {
    const double mid = .5 * (lo + hi);
    if (Jump(mid, q, s).downstream.phi < turn)
      lo = mid;
    else
      hi = mid;
  }
  return .5 * (lo + hi);
}
}  // namespace wedge
