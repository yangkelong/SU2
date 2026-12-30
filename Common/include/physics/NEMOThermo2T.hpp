/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOThermo2T.hpp
 *  \brief Neutral AIR-5 two-temperature caloric model in SI units, on CPU and CUDA.
 */
#pragma once

#include "NEMOThermoData.hpp"
#include <cfloat>
#include <cmath>

#if defined(__CUDACC__)
#define SU2_THERMAL_HD __host__ __device__
#define SU2_THERMAL_FUNCTION __host__ __device__ __noinline__ inline
#else
#define SU2_THERMAL_HD
#define SU2_THERMAL_FUNCTION inline
#endif

namespace su2::thermal {

/*! Total enthalpy and vibrational-electronic energy [J/kg], heat capacities [J/kg/K]. */
struct SpeciesState {
  double h, eve, cvtr, cvve;
};

/*! Partial derivatives at fixed translational temperature, on the selected branch. */
struct SpeciesDerivatives {
  double dhdtv, devedtv;
};

namespace detail {

constexpr double referenceT = 298.16;
constexpr double minFraction = 1.e-4;
constexpr double minT = 50., maxT = 80000.;

struct Curve {
  double h, cp, dh, dcp;
};

/*! NASA polynomial in units of the species gas constant. The enthalpy integration
 * constant occupies slot 8 in this ten-column format. */
SU2_THERMAL_HD inline Curve Polynomial(const Segment& segment, double x) {
  const auto* a = segment.c;
  const double y = 1. / x;
  const double h = a[8] - a[0] * y + a[1] * std::log(x) +
                   x * (a[2] + x * (a[3] / 2. + x * (a[4] / 3. + x * (a[5] / 4. + x * a[6] / 5.))));
  const double cp = y * (a[1] + y * a[0]) + a[2] + x * (a[3] + x * (a[4] + x * (a[5] + x * a[6])));
  const double dcp = -y * y * (a[1] + 2. * y * a[0]) + a[3] + x * (2. * a[4] + x * (3. * a[5] + x * 4. * a[6]));
  return {h, cp, cp, dcp};
}

/*! Shared segment convention (lo,hi]. The adjacent polynomial's weight
 * increases AWAY from a join, so neither h nor cp is necessarily continuous.
 * Extrapolate h at constant cp beyond the outermost endpoints. */
SU2_THERMAL_HD inline Curve Fit(const Species& sp, double tv) {
  const auto* f = sp.fit;
  if (tv <= f[0].lo || tv > f[2].hi) {
    const bool below = tv <= f[0].lo;
    const double x = below ? f[0].lo : f[2].hi;
    const auto b = Polynomial(f[below ? 0 : 2], x);
    return {b.h + b.cp * (tv - x), b.cp, b.cp, 0.};
  }
  const int k = tv <= f[0].hi ? 0 : tv <= f[1].hi ? 1 : 2;
  auto v = Polynomial(f[k], tv);
  const double lo = f[k].lo, hi = f[k].hi;
  const bool upper = k < 2 && tv > hi - .01 * hi;
  if (upper || (k > 0 && tv <= lo + .01 * lo)) {
    const double edge = upper ? hi : lo;
    const double dw = (upper ? -.5 : .5) / (.01 * edge);
    const double w = dw * (tv - edge);
    const auto adj = Polynomial(f[upper ? k + 1 : k - 1], tv);
    v.dcp += w * (adj.dcp - v.dcp) + dw * (adj.cp - v.cp);
    v.cp += w * (adj.cp - v.cp);
    v.dh = v.cp + dw * (adj.h - v.h);
    v.h += w * (adj.h - v.h);
  }
  return v;
}

/*! The heat-capacity floor transfers capacity from the translational-rotational
 * mode. Its dependence on Tv must also be included in the energy derivatives. */
SU2_THERMAL_HD inline SpeciesState Modes(const Table& db, int i, double t, double tv, SpeciesDerivatives& d) {
  const auto& sp = db.sp[i];
  const auto v = Fit(sp, tv);
  const double r = db.ru / sp.mass;
  const double cp = r * v.cp;
  const double rigid = (i < 3 ? 3.5 : 2.5) * r;
  const bool limited = cp - rigid < minFraction * cp;
  const double cvve = limited ? minFraction * cp : cp - rigid;
  const double cptr = limited ? cp - cvve : rigid;
  const double dcptr = limited ? (1. - minFraction) * r * v.dcp : 0.;
  const double h = r * v.h;
  const double dh = r * v.dh - cptr;
  d = {dh + dcptr * (t - tv), dh - dcptr * (tv - referenceT)};
  return {h + cptr * (t - tv), (h - sp.hRef) - cptr * (tv - referenceT), cptr - r, cvve};
}

}  // namespace detail

/*! Equilibrium enthalpy [J/kg]. Independent of hRef, for table initialization. */
SU2_THERMAL_FUNCTION double CurveH(const Table& db, int i, double tv) {
  return (db.ru / db.sp[i].mass) * detail::Fit(db.sp[i], tv).h;
}

SU2_THERMAL_FUNCTION SpeciesState Properties(const Table& db, int i, double t, double tv) {
  SpeciesDerivatives d;
  return detail::Modes(db, i, t, tv, d);
}

SU2_THERMAL_FUNCTION SpeciesDerivatives Derivatives(const Table& db, int i, double t, double tv) {
  SpeciesDerivatives d;
  detail::Modes(db, i, t, tv, d);
  return d;
}

namespace detail {

struct Sample {
  double x, residual, slope, cvtr;
};

/*! At fixed Tv the remaining energy equation is linear:
 * rhoInternal - rhoEve - sum_s rho_s (hRef_s - R_s Tref) = rhoCvtr(Tv) (T - Tref).
 * This lets us test the physical validity of T separately for each Tv root. */
struct Inversion {
  const Table& db;
  const double* rho;
  double target, sensible, scale, rhoR, seed;
  double bestT = 0., bestTv = 0., distance = maxT;

  SU2_THERMAL_FUNCTION Sample SampleAt(double tv) const {
    double energy = 0., slope = 0., cvtr = 0.;
    for (int i = 0; i < 5; ++i) {
      if (rho[i] == 0.) continue;
      SpeciesDerivatives d;
      const auto v = Modes(db, i, tv, tv, d);
      energy += rho[i] * v.eve;
      slope += rho[i] * d.devedtv;
      cvtr += rho[i] * v.cvtr;
    }
    return {tv, energy - target, slope, cvtr};
  }

  // Always test the energy itself. A short step or a narrow bracket may
  // indicate a jump in the fit, rather than a root.
  SU2_THERMAL_HD inline bool Accept(const Sample& v) {
    // Allow for cancellation of the formation enthalpy at low temperature
    // and for a relative temperature error of 1e-12 on steep, hot branches.
    const double tol = 16. * DBL_EPSILON * (scale + 8. * rhoR * v.x) + 1.e-12 * v.x * std::fabs(v.slope);
    if (!(std::isfinite(tol) && std::fabs(v.residual) <= tol && v.cvtr > 0. && std::isfinite(v.cvtr))) return false;
    const double t = referenceT + sensible / v.cvtr;
    if (!(t > minT && t < maxT && v.x > minT && v.x < maxT)) return false;
    const double dist = std::fabs(v.x - seed);
    if (dist < distance) {
      bestT = t;
      bestTv = v.x;
      distance = dist;
    }
    return true;
  }

  // Refine a continuous monotone piece. Either increasing or decreasing
  // energy is admissible. A Newton proposal must remain inside the bracket.
  SU2_THERMAL_FUNCTION void Bracket(Sample a, Sample b) {
    if (a.x > seed + distance || b.x < seed - distance) return;
    const bool leftRoot = Accept(a), rightRoot = Accept(b);
    if (leftRoot || rightRoot || (a.residual < 0.) == (b.residual < 0.)) return;
    for (int k = 0; k < 64; ++k) {
      const auto& end = std::fabs(a.residual) < std::fabs(b.residual) ? a : b;
      double x = .5 * (a.x + b.x);
      if (k < 10 && end.slope != 0.) {
        const double next = end.x - end.residual / end.slope;
        if (next > a.x && next < b.x) x = next;
      }
      if (!(x > a.x && x < b.x)) return;
      const auto v = SampleAt(x);
      if (Accept(v)) return;
      if ((v.residual < 0.) == (a.residual < 0.)) a = v;
      else b = v;
    }
  }

  // A capacity floor can produce a stationary point or a cusp inside a fit.
  // Split at a reversal of the actual energy slope, including either side
  // of a nonsmooth minimum.
  SU2_THERMAL_FUNCTION void Search(const Sample& a, const Sample& b) {
    if ((a.slope < 0.) == (b.slope < 0.)) {
      Bracket(a, b);
      return;
    }
    Sample l = a, r = b;
    for (int k = 0; k < 54; ++k) {
      const double mid = .5 * (l.x + r.x);
      if (!(mid > l.x && mid < r.x)) break;
      const auto v = SampleAt(mid);
      if ((v.slope < 0.) == (a.slope < 0.)) l = v;
      else r = v;
    }
    Bracket(a, l);
    Bracket(r, b);
  }

  // In the middle fit of AIR-5, atomic N can have a negative energy
  // slope before its capacity floor releases. Positive contributions
  // from the other species can make the resulting trough arbitrarily
  // narrow. Locate a negative sample by minimizing the slope there,
  // rather than assuming a fixed temperature grid will resolve it.
  SU2_THERMAL_FUNCTION Sample MiddleSplit(const Sample& a, const Sample& b) const {
    const auto& fit = db.sp[3].fit[1];
    constexpr double threshold = 2.5 / (1. - minFraction);
    if (Polynomial(fit, a.x).cp >= threshold) return a;
    double lo = a.x, hi = b.x;
    if (Polynomial(fit, hi).cp >= threshold) {
      double active = lo;
      for (int k = 0; k < 20; ++k) {
        const double mid = .5 * (active + hi);
        if (Polynomial(fit, mid).cp < threshold) active = mid;
        else hi = mid;
      }
    }
    // Golden-section search. Stop as soon as we can separate the two
    // reversals, without requiring the minimum itself to be accurate.
    constexpr double ratio = .61803398874989485;
    auto l = SampleAt(hi - ratio * (hi - lo)), r = SampleAt(lo + ratio * (hi - lo));
    for (int k = 0; k < 28; ++k) {
      if (l.slope < 0.) return l;
      if (r.slope < 0.) return r;
      if (l.slope < r.slope) {
        hi = r.x;
        r = l;
        l = SampleAt(hi - ratio * (hi - lo));
      } else {
        lo = l.x;
        l = r;
        r = SampleAt(lo + ratio * (hi - lo));
      }
    }
    return a;
  }

  SU2_THERMAL_FUNCTION bool Solve() {
    // Newton supplies a candidate radius for the branch search. Even a
    // nearby root can be on the far side of a small jump in the fit.
    auto v = SampleAt(seed);
    for (int k = 0; k < 10; ++k) {
      if (Accept(v)) {
        if (distance == 0.) return true;
        break;
      }
      if (v.slope == 0.) break;
      const double x = v.x - v.residual / v.slope;
      if (!(x > minT && x < maxT) || x == v.x) break;
      v = SampleAt(x);
    }

    // All five species share the same table boundaries. Keep both
    // one-sided values at each break in the blending convention.
    const auto& f = db.sp[0].fit;
    const double p = f[0].hi, q = f[1].hi;
    const double edges[] = {minT, f[0].lo, p - .01 * p, p, p + .01 * p,
                            q - .01 * q, q, q + .01 * q, f[2].hi, maxT};
    for (int j = 0; j < 9; ++j) {
      const double lo = std::nextafter(edges[j], maxT), hi = edges[j + 1];
      if (lo > seed + distance || hi < seed - distance) continue;
      const double first = std::fmax(lo, seed - distance), last = std::fmin(hi, seed + distance);
      auto a = SampleAt(first);
      const auto b = SampleAt(last);
      if (j == 4 && rho[3] > 0. && a.slope >= 0. && b.slope >= 0.) {
        const auto split = MiddleSplit(a, b);
        if (split.slope < 0.) {
          Search(a, split);
          a = split;
        }
      }
      Search(a, b);
    }
    return bestTv > 0.;
  }
};

}  // namespace detail

/*! Recover T and Tv [K] from partial densities [kg/m^3] and energy densities
 * [J/m^3] excluding kinetic energy. A negative rhoEve is valid with this datum.
 * Supply the previous Tv to select a local branch. On failure leave both
 * temperatures unchanged. Caller selects the table model via db.enabled. */
SU2_THERMAL_FUNCTION bool Invert(const Table& db, const double* rho, double rhoInternal, double rhoEve,
                                 double& t, double& tv) {
  if (!std::isfinite(rhoInternal) || !std::isfinite(rhoEve)) return false;
  double sensible = rhoInternal - rhoEve, scale = std::fabs(rhoEve), rhoR = 0., rigidCv = 0.;
  for (int i = 0; i < 5; ++i) {
    if (!(rho[i] >= 0.) || !std::isfinite(rho[i])) return false;
    const double r = db.ru / db.sp[i].mass;
    sensible -= rho[i] * (db.sp[i].hRef - r * detail::referenceT);
    scale += rho[i] * (std::fabs(db.sp[i].hRef) + r * detail::referenceT);
    rhoR += rho[i] * r;
    rigidCv += rho[i] * r * (i < 3 ? 2.5 : 1.5);
  }
  if (!(rhoR > 0.) || !std::isfinite(rhoR) || !std::isfinite(sensible) || !std::isfinite(scale)) return false;
  const double guess = tv > 0. && std::isfinite(tv) ? tv : detail::referenceT + sensible / rigidCv;
  const double seed = std::fmin(detail::maxT, std::fmax(detail::minT, guess));
  detail::Inversion solve{db, rho, rhoEve, sensible, scale, rhoR, seed};
  if (!solve.Solve()) return false;
  t = solve.bestT;
  tv = solve.bestTv;
  return true;
}

}  // namespace su2::thermal

#undef SU2_THERMAL_HD
#undef SU2_THERMAL_FUNCTION
