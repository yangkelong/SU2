/*!
 * \file su2_ausm.cuh
 * \brief Device AUSM and AUSMPLUSUP fluxes for stationary ideal-gas Euler flow.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

template <int D, bool PlusUp>
__device__ inline void ausm(const State<D>& l, const State<D>& r, const double* normal, const Options& o,
                            double* flux, double* jacLeft, double* jacRight) {
  static_assert(D == 2 || D == 3);
  double area2 = 0.0;
  for (int d = 0; d < D; ++d) area2 += normal[d] * normal[d];
  const double area = sqrt(area2);
  double unit[D], vnLeft = 0.0, vnRight = 0.0;
  for (int d = 0; d < D; ++d) {
    unit[d] = normal[d] / area;
    vnLeft += l.vel[d] * unit[d];
    vnRight += r.vel[d] * unit[d];
  }

  if constexpr (!PlusUp) {
    const double mLeft = vnLeft / l.a;
    const double mRight = vnRight / r.a;
    const double mPlus = fabs(mLeft) <= 1.0 ? 0.25 * (mLeft + 1.0) * (mLeft + 1.0)
                                            : 0.5 * (mLeft + fabs(mLeft));
    const double mMinus = fabs(mRight) <= 1.0 ? -0.25 * (mRight - 1.0) * (mRight - 1.0)
                                              : 0.5 * (mRight - fabs(mRight));
    const double pPlus = fabs(mLeft) <= 1.0
                             ? 0.25 * l.p * (mLeft + 1.0) * (mLeft + 1.0) * (2.0 - mLeft)
                             : 0.5 * l.p * (mLeft + fabs(mLeft)) / mLeft;
    const double pMinus = fabs(mRight) <= 1.0
                              ? 0.25 * r.p * (mRight - 1.0) * (mRight - 1.0) * (2.0 + mRight)
                              : 0.5 * r.p * (mRight - fabs(mRight)) / mRight;
    const double mFace = mPlus + mMinus;
    const double dissipation = fabs(mFace);
    const double rhoaLeft = l.rho * l.a, rhoaRight = r.rho * r.a;
    const double pressure = pPlus + pMinus;
    flux[0] = 0.5 * area *
              (mFace * (rhoaLeft + rhoaRight) - dissipation * (rhoaRight - rhoaLeft));
    for (int d = 0; d < D; ++d) {
      const double momentumLeft = rhoaLeft * l.vel[d], momentumRight = rhoaRight * r.vel[d];
      flux[d + 1] = 0.5 * area *
                        (mFace * (momentumLeft + momentumRight) -
                         dissipation * (momentumRight - momentumLeft)) +
                    normal[d] * pressure;
    }
    const double enthalpyLeft = rhoaLeft * l.h, enthalpyRight = rhoaRight * r.h;
    flux[D + 1] = 0.5 * area *
                  (mFace * (enthalpyLeft + enthalpyRight) -
                   dissipation * (enthalpyRight - enthalpyLeft));
  } else {
    const double gamma = o.gamma;
    const double criticalFactor = 2.0 * (gamma - 1.0) / (gamma + 1.0);
    const double aStarLeft = sqrt(criticalFactor * l.h);
    const double aStarRight = sqrt(criticalFactor * r.h);
    const double aHatLeft = aStarLeft * aStarLeft / fmax(aStarLeft, vnLeft);
    const double aHatRight = aStarRight * aStarRight / fmax(aStarRight, -vnRight);
    const double aFace = fmin(aHatLeft, aHatRight);
    const double mLeft = vnLeft / aFace, mRight = vnRight / aFace;
    const double mfSq = 0.5 * (mLeft * mLeft + mRight * mRight);
    const double mRefSq = fmin(1.0, fmax(mfSq, o.mach * o.mach));
    const double fa = 2.0 * sqrt(mRefSq) - mRefSq;
    const double alpha = 3.0 / 16.0 * (-4.0 + 5.0 * fa * fa);
    const double beta = 1.0 / 8.0;
    double mPlus, mMinus, betaLeft, betaRight;
    if (fabs(mLeft) <= 1.0) {
      const double p1 = 0.25 * (mLeft + 1.0) * (mLeft + 1.0);
      const double p2 = (mLeft * mLeft - 1.0) * (mLeft * mLeft - 1.0);
      mPlus = p1 + beta * p2;
      betaLeft = p1 * (2.0 - mLeft) + alpha * mLeft * p2;
    } else {
      mPlus = 0.5 * (mLeft + fabs(mLeft));
      betaLeft = mPlus / mLeft;
    }
    if (fabs(mRight) <= 1.0) {
      const double p1 = 0.25 * (mRight - 1.0) * (mRight - 1.0);
      const double p2 = (mRight * mRight - 1.0) * (mRight * mRight - 1.0);
      mMinus = -p1 - beta * p2;
      betaRight = p1 * (2.0 + mRight) - alpha * mRight * p2;
    } else {
      mMinus = 0.5 * (mRight - fabs(mRight));
      betaRight = mMinus / mRight;
    }
    const double rhoFace = 0.5 * (l.rho + r.rho);
    const double mp = -(0.25 / fa) * fmax(1.0 - mfSq, 0.0) * (r.p - l.p) /
                      (rhoFace * aFace * aFace);
    const double pu = -0.75 * fa * betaLeft * betaRight * 2.0 * rhoFace * aFace *
                      (vnRight - vnLeft);
    const double mFace = mPlus + mMinus + mp;
    const double mDot = aFace * (fmax(mFace, 0.0) * l.rho + fmin(mFace, 0.0) * r.rho);
    const double pressure = betaLeft * l.p + betaRight * r.p + pu;
    const double dissipation = fabs(mDot);
    flux[0] = area * mDot;
    for (int d = 0; d < D; ++d) {
      flux[d + 1] = area * (0.5 * mDot * (l.vel[d] + r.vel[d]) +
                            0.5 * dissipation * (l.vel[d] - r.vel[d])) +
                    normal[d] * pressure;
    }
    flux[D + 1] = area * (0.5 * mDot * (l.h + r.h) +
                          0.5 * dissipation * (l.h - r.h));
  }

  if (jacLeft) roeJacobian(l, r, normal, o.gamma, 0.5, 0.0, jacLeft, jacRight);
}
