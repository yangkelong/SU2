/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
/*! \file NEMOTransferJac.hpp
 *  \brief Conservative source derivatives for the neutral AIR-5 two-temperature tables.
 */
#pragma once

#include "NEMOKinetics.hpp"
#include "NEMOThermoJac.hpp"

#if defined(__CUDACC__)
#define SU2_TRANSFER_JAC __host__ __device__ __noinline__ inline
#elif defined(__GNUC__) || defined(__clang__)
#define SU2_TRANSFER_JAC __attribute__((noinline)) inline
#else
#define SU2_TRANSFER_JAC inline
#endif

namespace su2::thermal {
namespace detail {

/*! Derivatives of five reversible progress rates. Concentration products
 * are differentiated directly, including absent species and repeated atoms. */
SU2_TRANSFER_JAC void ProductionJacobian(const Table& db, const kinetics::Mechanism& mech, const double* v, int nv,
                                        const double* dt, const double* dv, double* omega, double* jac) {
  enum { N2, O2, NO, N, O };
  const int lhs[5][2] = {{N2, -1}, {O2, -1}, {NO, -1}, {N2, O}, {NO, O}};
  const int rhs[5][2] = {{N, N}, {O, O}, {N, O}, {NO, N}, {O2, N}};
  const double t = v[5], tv = v[6];
  double mass[5], c[5];
  for (int i = 0; i < 5; ++i) {
    mass[i] = db.sp[i].mass;
    c[i] = 1.e-3 * v[i] / mass[i];
  }
  kinetics::Rate rates[5];
  kinetics::Evaluate(mech, mass, v, t, tv, omega, rates);
  for (int k = 0; k < 5; ++k) {
    const auto& r = mech.reactions[k];
    const auto& q = rates[k];
    const int a = lhs[k][0], b = lhs[k][1], x = rhs[k][0], y = rhs[k][1];
    // Logarithmic temperature slopes. At each hard limit use the saturated side.
    const double z = 1.e4 / q.tb;
    const double dlogK = r.kc[0] / z - r.kc[2] - r.kc[3] * z - 2. * r.kc[4] * z * z;
    const double sf = q.tf > r.tmin && q.tf < r.tmax ? q.qf * (r.b + r.theta / q.tf) : 0.;
    const double sb = q.tb > r.tminBack && q.tb < r.tmaxBack ? q.qb * (r.b + r.theta / q.tb - dlogK) : 0.;
    const double slopeT = (sf * r.af - sb * r.ab) / t;
    const double slopeTv = (sf * (1. - r.af) - sb * (1. - r.ab)) / tv;
    // The collider factor also has a derivative when its concentration is zero.
    const double collider = k < 3 ? q.kf * c[a] - q.kb * c[x] * c[y] : 0.;
    for (int j = 0; j < nv; ++j) {
      double dq = slopeT * dt[j] + slopeTv * dv[j];
      if (j < 5) {
        const double df = (j == a ? (b < 0 ? 1. : c[b]) : 0.) + (j == b ? c[a] : 0.);
        const double dr = (j == x ? c[y] : 0.) + (j == y ? c[x] : 0.);
        dq += (q.cm * (q.kf * df - q.kb * dr) + collider * r.eff[j]) * (1.e-3 / mass[j]);
      }
      dq *= 1.e3;  // mol/cm^3 to kmol/m^3
      jac[a * nv + j] -= mass[a] * dq;
      if (b >= 0) jac[b * nv + j] -= mass[b] * dq;
      jac[x * nv + j] += mass[x] * dq;
      jac[y * nv + j] += mass[y] * dq;
    }
  }
}

struct Frequency {
  double value, t, p, rho[5];  // Partial derivatives at fixed values of the other primitive arguments.
};

/*! Differentiate both collision laws, the heavy-particle mole fractions
 * within Millikan-White and the molecular weights of the final average. */
SU2_TRANSFER_JAC Frequency RelaxationGradient(const Table& db, const double* rho, double t, double pressure) {
  Frequency result{};
  double mol[5], total = 0.;
  for (int i = 0; i < 5; ++i) {
    mol[i] = rho[i] / db.sp[i].mass;
    total += mol[i];
  }
  const double molecules = mol[0] + mol[1] + mol[2];
  // The source defines a separate zero branch in purely atomic gas.
  if (molecules <= 0. || total <= 0. || pressure <= 0.) return result;

  const double temp = t < 200. ? 200. : t;
  const double invCbrt = 1. / std::cbrt(temp);
  const double atm = pressure / 101325.;
  const double ratio = 50000. / temp;
  const double sigma = 1.e-21 * ratio * ratio;
  double freq[3]{};
  for (int i = 0; i < 3; ++i) {
    const double mi = db.sp[i].mass;
    double pair[5], collisions = 0., slope = 0.;
    for (int j = 0; j < 5; ++j) {
      const double mj = db.sp[j].mass;
      const double mu = mi * mj / (mi + mj);
      const double a = db.sp[i].alantel * std::sqrt(2. * mu / mi);
      const double b = .015 * std::sqrt(std::sqrt(mu));
      pair[j] = std::exp(18.42 - a * (invCbrt - b));
      collisions += mol[j] * pair[j];
      slope += mol[j] * pair[j] * a;
    }
    const double mean = collisions / total;
    const double mw = atm * mean;
    const double park = total * sigma * std::sqrt(temp / mi) / 1.1412e-29;
    if (park <= 0.) continue;
    const double weight = mol[i] / molecules;
    const double correction = 1. + mw / park;
    freq[i] = mw / correction;
    result.value += weight * mw / correction;  // Match Sources at the residual limiter threshold.
    // d(mw*park/(mw+park)) = (park/(mw+park))^2 d(mw) + (mw/(mw+park))^2 d(park).
    const double fm = park / (mw + park), fp = mw / (mw + park);
    const double wm = weight * fm * fm, wp = weight * fp * fp;
    result.p += wm * mean / 101325.;
    if (t >= 200.) result.t += (wm * atm * (slope / total) * invCbrt / 3. - 1.5 * wp * park) / temp;
    for (int j = 0; j < 5; ++j)
      result.rho[j] += (wm * atm * (pair[j] - mean) + wp * park) / (total * db.sp[j].mass);
  }
  // Use pairwise differences to avoid cancellation for a dominant molecule.
  // All three frequencies are needed, even for a molecule of zero density.
  for (int i = 0; i < 3; ++i) {
    double diff = 0.;
    for (int k = 0; k < 3; ++k) diff += (mol[k] / molecules) * (freq[i] - freq[k]);
    result.rho[i] += diff / (molecules * db.sp[i].mass);
  }
  return result;
}

}  // namespace detail

/*! Overwrite the row-major (5 + dim + 2)^2 derivative dS/dU, before volume
 * weighting and residual subtraction. v = [rho_s,T,Tv,u,p,rho,h,a,rhoCvtr,rhoCvve],
 * U = [rho_s,momentum,rhoE,rhoEve]. Use positive T and Tv. vtLimit is in W/m^3.
 */
SU2_TRANSFER_JAC void SourceJacobian(const Table& db, const kinetics::Mechanism& mech, int dim, const double* v,
                                    bool frozen, double* jac, double vtLimit = -1.) {
  const int nv = 5 + dim + 2, last = nv - 1;
  for (int k = 0; k < nv * nv; ++k) jac[k] = 0.;
  const double t = v[5], tv = v[6], pressure = v[nv], density = v[nv + 1], capacity = v[nv + 5];
  if (density <= 0.) return;
  double dt[10], dv[10], dp[10], omega[5]{};
  StateJacobian(db, dim, v, dt, dv, dp, nullptr);
  if (!frozen) detail::ProductionJacobian(db, mech, v, nv, dt, dv, omega, jac);

  double cvve[5], slope = 0., rhoEve = 0.;
  for (int i = 0; i < 5; ++i) {
    const auto state = Properties(db, i, t, tv);
    cvve[i] = state.cvve;
    rhoEve += v[i] * state.eve;
    slope += v[i] * CvveSlope(db, i, tv);
  }
  const auto f = capacity > 0. ? detail::RelaxationGradient(db, v, t, pressure) : detail::Frequency{};
  const double eve = rhoEve / density, production = omega[0] + omega[1] + omega[2];
  const double source = capacity * (t - tv) * f.value + eve * production;
  if (vtLimit > 0. && std::fabs(source) > vtLimit) return;

  for (int j = 0; j < nv; ++j) {
    const double df = f.t * dt[j] + f.p * dp[j] + (j < 5 ? f.rho[j] : 0.);
    const double dc = slope * dv[j] + (j < 5 ? cvve[j] : 0.);
    const double dvt = capacity * f.value * (dt[j] - dv[j]) + (t - tv) * (f.value * dc + capacity * df);
    // The numerator of the specific mode energy is exactly the last conserved variable.
    const double de = ((j == last ? 1. : 0.) - (j < 5 ? eve : 0.)) / density;
    const double dw = jac[j] + jac[nv + j] + jac[2 * nv + j];
    jac[last * nv + j] = dvt + eve * dw + production * de;
  }
}

}  // namespace su2::thermal

#undef SU2_TRANSFER_JAC
