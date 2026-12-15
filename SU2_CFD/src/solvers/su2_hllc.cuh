/*!
 * \file su2_hllc.cuh
 * \brief Ideal-gas HLLC flux and analytic implicit Jacobians on a fixed grid.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

template <int D>
struct HllcFace {
  double unit[D];
  double area, vnL, vnR, speed2L, speed2R;
  double sL, sR, sM, pStar, rhoDen;
};

template <int D>
__device__ inline void hllcPhysicalFlux(const State<D>& s, const double* normal, double* flux) {
  double vn = 0.0;
  for (int d = 0; d < D; ++d) vn += s.vel[d] * normal[d];
  flux[0] = s.rho * vn;
  for (int d = 0; d < D; ++d) flux[d + 1] = s.rho * s.vel[d] * vn + s.p * normal[d];
  flux[D + 1] = s.rho * s.h * vn;
}

template <int D>
__device__ inline void hllcStarState(const State<D>& s, const HllcFace<D>& f, double vn, double sWave,
                                     double* star) {
  const double invOmega = sWave - f.sM;
  const double rhoRatio = (sWave - vn) / invOmega;
  const double energy = s.h - s.p / s.rho;
  star[0] = rhoRatio * s.rho;
  for (int d = 0; d < D; ++d)
    star[d + 1] = rhoRatio * s.rho * s.vel[d] + (f.pStar - s.p) * f.unit[d] / invOmega;
  star[D + 1] = rhoRatio * s.rho * energy - (s.p * vn - f.pStar * f.sM) / invOmega;
}

template <int D>
__device__ inline void hllcStarFlux(const HllcFace<D>& f, const double* star, double* flux) {
  flux[0] = f.area * f.sM * star[0];
  for (int d = 0; d < D; ++d)
    flux[d + 1] = f.area * (f.sM * star[d + 1] + f.pStar * f.unit[d]);
  flux[D + 1] = f.area * f.sM * (star[D + 1] + f.pStar);
}

template <int D>
__device__ inline void hllcLeftStarJacobian(const State<D>& l, const State<D>& r, const HllcFace<D>& f,
                                            double gamma, const double* star, double* jacLeft, double* jacRight) {
  constexpr int N = D + 2;
  const double gm1 = gamma - 1.0;
  const double eStar = star[N - 1];
  const double omega = 1.0 / (f.sL - f.sM);
  const double omegaSM = omega * f.sM;
  double dPI[N], dSm[N], dRhoStar[N], dpStar[N], dEStar[N];

  dPI[0] = 0.5 * gm1 * f.speed2L;
  for (int d = 0; d < D; ++d) dPI[d + 1] = -gm1 * l.vel[d];
  dPI[N - 1] = gm1;

  dSm[0] = (-f.vnL * f.vnL + f.sM * f.sL + dPI[0]) / f.rhoDen;
  for (int d = 0; d < D; ++d)
    dSm[d + 1] = (f.unit[d] * (2.0 * f.vnL - f.sL - f.sM) + dPI[d + 1]) / f.rhoDen;
  dSm[N - 1] = dPI[N - 1] / f.rhoDen;

  dRhoStar[0] = omega * (f.sL + star[0] * dSm[0]);
  for (int d = 0; d < D; ++d) dRhoStar[d + 1] = omega * (-f.unit[d] + star[0] * dSm[d + 1]);
  dRhoStar[N - 1] = omega * star[0] * dSm[N - 1];

  for (int col = 0; col < N; ++col) {
    dpStar[col] = l.rho * (f.sR - f.vnR) * dSm[col];
    dEStar[col] = omega * (f.sM * dpStar[col] + (eStar + f.pStar) * dSm[col]);
  }
  dEStar[0] += omega * f.vnL * (l.h - dPI[0]);
  for (int d = 0; d < D; ++d)
    dEStar[d + 1] += omega * (-f.unit[d] * l.h - f.vnL * dPI[d + 1]);
  dEStar[N - 1] += omega * (f.sL - f.vnL - f.vnL * dPI[N - 1]);

  for (int col = 0; col < N; ++col)
    jacLeft[col] = f.area * (f.sM * dRhoStar[col] + star[0] * dSm[col]);
  for (int row = 0; row < D; ++row) {
    double* jac = jacLeft + (row + 1) * N;
    for (int col = 0; col < N; ++col)
      jac[col] = (omegaSM + 1.0) * (f.unit[row] * dpStar[col] + star[row + 1] * dSm[col]);
    jac[0] += omegaSM * l.vel[row] * f.vnL;
    jac[row + 1] += omegaSM * (f.sL - f.vnL);
    for (int d = 0; d < D; ++d) jac[d + 1] -= omegaSM * l.vel[row] * f.unit[d];
    for (int col = 0; col < N; ++col) {
      jac[col] -= omegaSM * dPI[col] * f.unit[row];
      jac[col] *= f.area;
    }
  }
  double* energy = jacLeft + (N - 1) * N;
  for (int col = 0; col < N; ++col)
    energy[col] = f.area * (f.sM * (dEStar[col] + dpStar[col]) + (eStar + f.pStar) * dSm[col]);

  if (!jacRight) return;

  /*--- Mirrored contact derivative: the right-state terms enter with the
   * opposite sign, while sL, sR and the contact denominator stay frozen. ---*/
  dSm[0] = (f.vnR * f.vnR - f.sM * f.sR - 0.5 * gm1 * f.speed2R) / f.rhoDen;
  for (int d = 0; d < D; ++d)
    dSm[d + 1] = -(f.unit[d] * (2.0 * f.vnR - f.sR - f.sM) - gm1 * r.vel[d]) / f.rhoDen;
  dSm[N - 1] = -gm1 / f.rhoDen;
  for (int col = 0; col < N; ++col) {
    dpStar[col] = r.rho * (f.sL - f.vnL) * dSm[col];
    dEStar[col] = omega * (f.sM * dpStar[col] + (eStar + f.pStar) * dSm[col]);
    jacRight[col] = f.area * star[0] * (omegaSM + 1.0) * dSm[col];
  }
  for (int row = 0; row < D; ++row) {
    double* jac = jacRight + (row + 1) * N;
    for (int col = 0; col < N; ++col)
      jac[col] = f.area * (omegaSM + 1.0) *
                 (star[row + 1] * dSm[col] + f.unit[row] * dpStar[col]);
  }
  energy = jacRight + (N - 1) * N;
  for (int col = 0; col < N; ++col)
    energy[col] = f.area * (f.sM * (dEStar[col] + dpStar[col]) + (eStar + f.pStar) * dSm[col]);
}

template <int D>
__device__ inline void hllcRightStarJacobian(const State<D>& l, const State<D>& r, const HllcFace<D>& f,
                                             double gamma, const double* star, double* jacLeft, double* jacRight) {
  constexpr int N = D + 2;
  const double gm1 = gamma - 1.0;
  const double eStar = star[N - 1];
  const double omega = 1.0 / (f.sR - f.sM);
  const double omegaSM = omega * f.sM;
  double dPI[N], dSm[N], dRhoStar[N], dpStar[N], dEStar[N];

  dSm[0] = (-f.vnL * f.vnL + f.sM * f.sL + 0.5 * gm1 * f.speed2L) / f.rhoDen;
  for (int d = 0; d < D; ++d)
    dSm[d + 1] = (f.unit[d] * (2.0 * f.vnL - f.sL - f.sM) - gm1 * l.vel[d]) / f.rhoDen;
  dSm[N - 1] = gm1 / f.rhoDen;
  for (int col = 0; col < N; ++col) {
    dpStar[col] = l.rho * (f.sR - f.vnR) * dSm[col];
    dEStar[col] = omega * (f.sM * dpStar[col] + (eStar + f.pStar) * dSm[col]);
    jacLeft[col] = f.area * star[0] * (omegaSM + 1.0) * dSm[col];
  }
  for (int row = 0; row < D; ++row) {
    double* jac = jacLeft + (row + 1) * N;
    for (int col = 0; col < N; ++col)
      jac[col] = f.area * (omegaSM + 1.0) *
                 (star[row + 1] * dSm[col] + f.unit[row] * dpStar[col]);
  }
  double* energy = jacLeft + (N - 1) * N;
  for (int col = 0; col < N; ++col)
    energy[col] = f.area * (f.sM * (dEStar[col] + dpStar[col]) + (eStar + f.pStar) * dSm[col]);

  if (!jacRight) return;

  dPI[0] = 0.5 * gm1 * f.speed2R;
  for (int d = 0; d < D; ++d) dPI[d + 1] = -gm1 * r.vel[d];
  dPI[N - 1] = gm1;

  /*--- This is the mirror of the own-state derivative in the left star. ---*/
  dSm[0] = -(-f.vnR * f.vnR + f.sM * f.sR + dPI[0]) / f.rhoDen;
  for (int d = 0; d < D; ++d)
    dSm[d + 1] = -(f.unit[d] * (2.0 * f.vnR - f.sR - f.sM) + dPI[d + 1]) / f.rhoDen;
  dSm[N - 1] = -dPI[N - 1] / f.rhoDen;

  dRhoStar[0] = omega * (f.sR + star[0] * dSm[0]);
  for (int d = 0; d < D; ++d) dRhoStar[d + 1] = omega * (-f.unit[d] + star[0] * dSm[d + 1]);
  dRhoStar[N - 1] = omega * star[0] * dSm[N - 1];

  for (int col = 0; col < N; ++col) {
    dpStar[col] = r.rho * (f.sL - f.vnL) * dSm[col];
    dEStar[col] = omega * (f.sM * dpStar[col] + (eStar + f.pStar) * dSm[col]);
  }
  dEStar[0] += omega * f.vnR * (r.h - dPI[0]);
  for (int d = 0; d < D; ++d)
    dEStar[d + 1] += omega * (-f.unit[d] * r.h - f.vnR * dPI[d + 1]);
  dEStar[N - 1] += omega * (f.sR - f.vnR - f.vnR * dPI[N - 1]);

  for (int col = 0; col < N; ++col)
    jacRight[col] = f.area * (f.sM * dRhoStar[col] + star[0] * dSm[col]);
  for (int row = 0; row < D; ++row) {
    double* jac = jacRight + (row + 1) * N;
    for (int col = 0; col < N; ++col)
      jac[col] = (omegaSM + 1.0) * (f.unit[row] * dpStar[col] + star[row + 1] * dSm[col]);
    jac[0] += omegaSM * r.vel[row] * f.vnR;
    jac[row + 1] += omegaSM * (f.sR - f.vnR);
    for (int d = 0; d < D; ++d) jac[d + 1] -= omegaSM * r.vel[row] * f.unit[d];
    for (int col = 0; col < N; ++col) {
      jac[col] -= omegaSM * dPI[col] * f.unit[row];
      jac[col] *= f.area;
    }
  }
  energy = jacRight + (N - 1) * N;
  for (int col = 0; col < N; ++col)
    energy[col] = f.area * (f.sM * (dEStar[col] + dpStar[col]) + (eStar + f.pStar) * dSm[col]);
}

template <int D>
__device__ inline void hllc(const State<D>& l, const State<D>& r, const double* normal, const Options& o,
                            double* flux, double* jacLeft, double* jacRight) {
  static_assert(D == 2 || D == 3);
  constexpr int N = D + 2;
  HllcFace<D> f;
  double area2 = 0.0;
  for (int d = 0; d < D; ++d) area2 += normal[d] * normal[d];
  f.area = sqrt(area2);
  for (int d = 0; d < D; ++d) f.unit[d] = normal[d] / f.area;

  f.vnL = f.vnR = f.speed2L = f.speed2R = 0.0;
  for (int d = 0; d < D; ++d) {
    f.vnL += l.vel[d] * f.unit[d];
    f.vnR += r.vel[d] * f.unit[d];
    f.speed2L += l.vel[d] * l.vel[d];
    f.speed2R += r.vel[d] * r.vel[d];
  }

  const double sqrtRhoL = sqrt(l.rho), sqrtRhoR = sqrt(r.rho);
  const double invRhoSum = 1.0 / (sqrtRhoL + sqrtRhoR);
  const double roeH = (sqrtRhoL * l.h + sqrtRhoR * r.h) * invRhoSum;
  double roeVn = 0.0, roeSpeed2 = 0.0;
  for (int d = 0; d < D; ++d) {
    const double vel = (sqrtRhoL * l.vel[d] + sqrtRhoR * r.vel[d]) * invRhoSum;
    roeVn += vel * f.unit[d];
    roeSpeed2 += vel * vel;
  }
  const double roeA = sqrt((o.gamma - 1.0) * (roeH - 0.5 * roeSpeed2));
  f.sL = fmin(roeVn - roeA, f.vnL - l.a);
  f.sR = fmax(roeVn + roeA, f.vnR + r.a);
  f.rhoDen = r.rho * (f.sR - f.vnR) - l.rho * (f.sL - f.vnL);
  f.sM = (l.p - r.p - l.rho * f.vnL * (f.sL - f.vnL) +
          r.rho * f.vnR * (f.sR - f.vnR)) / f.rhoDen;
  f.pStar = r.rho * (f.vnR - f.sR) * (f.vnR - f.sM) + r.p;

  double star[N];
  if (f.sM > 0.0) {
    if (f.sL > 0.0) {
      hllcPhysicalFlux(l, normal, flux);
      if (!jacLeft) return;
      inviscidJacobian(l, normal, o.gamma, 1.0, jacLeft);
      if (jacRight)
        for (int k = 0; k < N * N; ++k) jacRight[k] = 0.0;
    } else {
      hllcStarState(l, f, f.vnL, f.sL, star);
      hllcStarFlux(f, star, flux);
      if (!jacLeft) return;
      hllcLeftStarJacobian(l, r, f, o.gamma, star, jacLeft, jacRight);
    }
  } else {
    if (f.sR < 0.0) {
      hllcPhysicalFlux(r, normal, flux);
      if (!jacLeft) return;
      for (int k = 0; k < N * N; ++k) jacLeft[k] = 0.0;
      if (jacRight) inviscidJacobian(r, normal, o.gamma, 1.0, jacRight);
    } else {
      hllcStarState(r, f, f.vnR, f.sR, star);
      hllcStarFlux(f, star, flux);
      if (!jacLeft) return;
      hllcRightStarJacobian(l, r, f, o.gamma, star, jacLeft, jacRight);
    }
  }
}
