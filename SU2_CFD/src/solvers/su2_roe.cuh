/*!
 * \file su2_roe.cuh
 * \brief First-order Euler edge operators for the stationary, ideal-gas Roe scheme.
 * \version 8.6.0 "Harrier"
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cmath>

namespace su2gpu {

/*--- The time-step spectral radius uses arithmetic face averages, not Roe averages.
 * Pass the interior state twice on a far-field face. Slip walls do not contribute. ---*/
template <int Dim>
__device__ inline double spectralRadius(const State<Dim>& left, const State<Dim>& right, const double* normal) {
  double vl = 0.0, vr = 0.0, area2 = 0.0;
  for (int d = 0; d < Dim; ++d) {
    vl += left.vel[d] * normal[d];
    vr += right.vel[d] * normal[d];
    area2 += normal[d] * normal[d];
  }
  return fabs(0.5 * (vl + vr)) + 0.5 * (left.a + right.a) * sqrt(area2);
}

/*--- The convective eigenvalues coincide. Apply lambda * I to the conservative
 * jump and correct only the two acoustic waves. This evaluates P |Lambda| P^-1
 * without per-thread dense matrices, including the entropy fix on all waves. ---*/
template <int Dim>
struct RoeWaves {
  double vel[Dim], unit[Dim];
  double vn, kinetic, h, a, gm1OverA2, lambda, plusCoeff, minusCoeff, scale;

  __device__ inline RoeWaves(const State<Dim>& left, const State<Dim>& right, const double* normal, double gamma,
                             double kappa, double entropyFix) {
    static_assert(Dim == 2 || Dim == 3);
    double area2 = 0.0;
    for (int d = 0; d < Dim; ++d) area2 += normal[d] * normal[d];
    const double area = sqrt(area2);
    const double invArea = area > 0.0 ? 1.0 / area : 0.0;
    const double ratio = sqrt(right.rho / left.rho);
    const double weight = 1.0 / (1.0 + ratio);
    h = (left.h + ratio * right.h) * weight;
    vn = 0.0;
    double speed2 = 0.0;
    for (int d = 0; d < Dim; ++d) {
      unit[d] = normal[d] * invArea;
      vel[d] = (left.vel[d] + ratio * right.vel[d]) * weight;
      speed2 += vel[d] * vel[d];
      vn += vel[d] * unit[d];
    }
    kinetic = 0.5 * speed2;
    const double a2 = (gamma - 1.0) * (h - kinetic);
    a = sqrt(a2);
    gm1OverA2 = (gamma - 1.0) / a2;
    const double floor = entropyFix * (fabs(vn) + a);
    lambda = fmax(fabs(vn), floor);
    plusCoeff = 0.5 * (fmax(fabs(vn + a), floor) - lambda);
    minusCoeff = 0.5 * (fmax(fabs(vn - a), floor) - lambda);
    scale = (1.0 - kappa) * area;
  }

  __device__ inline void apply(const double* jump, double* diss) const {
    double vdm = 0.0, ndm = 0.0;
    for (int d = 0; d < Dim; ++d) {
      vdm += vel[d] * jump[d + 1];
      ndm += unit[d] * jump[d + 1];
    }
    const double dpOverA2 = gm1OverA2 * (jump[Dim + 1] - vdm + kinetic * jump[0]);
    const double dNormal = (ndm - vn * jump[0]) / a;
    const double plus = plusCoeff * (dpOverA2 + dNormal), minus = minusCoeff * (dpOverA2 - dNormal);
    const double acoustic = plus + minus, pressure = a * (plus - minus);
    diss[0] = scale * (lambda * jump[0] + acoustic);
    for (int d = 0; d < Dim; ++d)
      diss[d + 1] = scale * (lambda * jump[d + 1] + acoustic * vel[d] + pressure * unit[d]);
    diss[Dim + 1] = scale * (lambda * jump[Dim + 1] + acoustic * h + pressure * vn);
  }
};

/*--- See CRoeScheme::finalizeFlux in numerics_simd/flow/convection/upwind.hpp.
 * The normal points from the left node to the right node and includes the face area.
 * Add the result to the left residual and subtract it from the right residual. ---*/
template <int Dim>
__device__ inline void roe(const State<Dim>& left, const State<Dim>& right, const double* normal, double gamma,
                           double kappa, double entropyFix, double* flux, double weight = 1.0) {
  RoeWaves<Dim> waves(left, right, normal, gamma, kappa, entropyFix);
  waves.scale *= weight;
  double jump[Dim + 2], diss[Dim + 2];
  double massL = 0.0, massR = 0.0;
  jump[0] = right.rho - left.rho;
  for (int d = 0; d < Dim; ++d) {
    const double ml = left.rho * left.vel[d], mr = right.rho * right.vel[d];
    massL += ml * normal[d];
    massR += mr * normal[d];
    jump[d + 1] = mr - ml;
  }
  jump[Dim + 1] = (right.rho * right.h - right.p) - (left.rho * left.h - left.p);
  waves.apply(jump, diss);
  flux[0] = 0.5 * (massL + massR) - diss[0];
  for (int d = 0; d < Dim; ++d) {
    const double central = massL * left.vel[d] + massR * right.vel[d] + normal[d] * (left.p + right.p);
    flux[d + 1] = 0.5 * central - diss[d + 1];
  }
  flux[Dim + 1] = 0.5 * (massL * left.h + massR * right.h) - diss[Dim + 1];
}

/*--- Euler flux Jacobian projected on the area normal. ---*/
template <int Dim>
__device__ inline void inviscidJacobian(const State<Dim>& state, const double* normal, double gamma, double scale,
                                        double* jac) {
  constexpr int N = Dim + 2;
  const double gm1 = gamma - 1.0;
  double speed2 = 0.0, vn = 0.0;
  for (int d = 0; d < Dim; ++d) {
    speed2 += state.vel[d] * state.vel[d];
    vn += state.vel[d] * normal[d];
  }
  const double phi = 0.5 * gm1 * speed2;
  const double enthalpy = gamma * (state.h - state.p / state.rho) - phi;
  jac[0] = jac[N - 1] = 0.0;
  for (int d = 0; d < Dim; ++d) {
    jac[d + 1] = scale * normal[d];
    auto* row = jac + N * (d + 1);
    row[0] = scale * (normal[d] * phi - state.vel[d] * vn);
    for (int j = 0; j < Dim; ++j)
      row[j + 1] = scale * (normal[j] * state.vel[d] - gm1 * normal[d] * state.vel[j]);
    row[d + 1] += scale * vn;
    row[N - 1] = scale * gm1 * normal[d];
  }
  auto* energy = jac + N * (N - 1);
  energy[0] = scale * vn * (phi - enthalpy);
  for (int d = 0; d < Dim; ++d) energy[d + 1] = scale * (normal[d] * enthalpy - gm1 * state.vel[d] * vn);
  energy[N - 1] = scale * gamma * vn;
}

/*--- SU2 freezes the Roe dissipation matrix in its approximate implicit Jacobian.
 * Interior faces use the SIMD central Jacobian weight kappa. A null right block
 * denotes a far-field face, where CUpwRoeBase_Flow uses weight 0.5 and holds
 * the characteristic exterior state fixed. Both paths scale dissipation by 1-kappa. ---*/
template <int Dim>
__device__ inline void roeJacobian(const State<Dim>& left, const State<Dim>& right, const double* normal,
                                   double gamma, double kappa, double entropyFix, double* jacLeft, double* jacRight,
                                   double weight = 1.0, bool scalarScheme = false) {
  constexpr int N = Dim + 2;
  RoeWaves<Dim> waves(left, right, normal, gamma, kappa, entropyFix);
  // LOW_MACH_CORR selects scalar CUpwRoe_Flow on the CPU. Only the SIMD
  // scheme also scales the approximate Jacobian by the sensor.
  if (!scalarScheme) waves.scale *= weight;
  const double central = jacRight && !scalarScheme ? kappa : 0.5;
  inviscidJacobian(left, normal, gamma, central, jacLeft);
  if (jacRight) inviscidJacobian(right, normal, gamma, central, jacRight);
  #pragma unroll
  for (int col = 0; col < N; ++col) {
    double basis[N] = {}, diss[N];
    basis[col] = 1.0;
    waves.apply(basis, diss);
    for (int row = 0; row < N; ++row) {
      jacLeft[row * N + col] += diss[row];
      if (jacRight) jacRight[row * N + col] -= diss[row];
    }
  }
}

}  // namespace su2gpu
