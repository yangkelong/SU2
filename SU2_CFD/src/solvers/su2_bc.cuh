/*!
 * \file su2_bc.cuh
 * \brief Far-field Riemann invariants and slip-wall projection for stationary Euler flow.
 * \version 8.6.0 "Harrier"
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cmath>

namespace su2gpu {

/*--- Mirror CEulerSolver::BC_Far_Field for a stationary perfect gas. SU2's
 * vertex normals point into the fluid. Roe needs the outward normal. ---*/
template <int Dim>
__device__ inline void boundaryFlux(const State<Dim>& interior, const State<Dim>& freestream, const double* normal,
                                    double gamma, double kappa, double entropyFix, double* flux,
                                    double* jacLeft = nullptr, State<Dim>* far = nullptr, double tke = 0) {
  for (int v = 0; v < Dim + 2; ++v) flux[v] = 0.0;

  double outward[Dim], unit[Dim], area2 = 0.0;
  for (int d = 0; d < Dim; ++d) {
    outward[d] = -normal[d];
    area2 += normal[d] * normal[d];
  }
  if (area2 == 0.0) {
    if (jacLeft)
      for (int k = 0; k < (Dim + 2) * (Dim + 2); ++k) jacLeft[k] = 0.0;
    return;
  }
  const double area = sqrt(area2);
  double vn = 0.0, vnInf = 0.0;
  for (int d = 0; d < Dim; ++d) {
    unit[d] = outward[d] / area;
    vn += interior.vel[d] * unit[d];
    vnInf += freestream.vel[d] * unit[d];
  }

  const double gm1 = gamma - 1.0;
  const double a = sqrt(gamma * interior.p / interior.rho);
  const double aInf = sqrt(gamma * freestream.p / freestream.rho);
  const double plus = (vnInf > -aInf) ? vn + 2.0 * a / gm1 : vnInf + 2.0 * aInf / gm1;
  const double minus = (vnInf > aInf) ? vn - 2.0 * a / gm1 : vnInf - 2.0 * aInf / gm1;
  const double speed = 0.25 * (plus - minus) * gm1;
  const double delta = 0.5 * (plus + minus) - (vnInf > 0.0 ? vn : vnInf);
  const auto& source = vnInf > 0.0 ? interior : freestream;
  const double entropy = pow(source.rho, gamma) / source.p;

  State<Dim> exterior;
  exterior.rho = pow(entropy * speed * speed / gamma, 1.0 / gm1);
  exterior.p = exterior.rho * speed * speed / gamma;
  exterior.a = fabs(speed);
  double velocity2 = 0.0;
  for (int d = 0; d < Dim; ++d) {
    exterior.vel[d] = source.vel[d] + delta * unit[d];
    velocity2 += exterior.vel[d] * exterior.vel[d];
  }
  exterior.h = exterior.p / (gm1 * exterior.rho) + 0.5 * velocity2 + exterior.p / exterior.rho + tke;
  if (far) *far = exterior;
  roe<Dim>(interior, exterior, outward, gamma, kappa, entropyFix, flux);
  /*--- SU2 adds only the interior Jacobian to this point's diagonal block,
   * treating the characteristic exterior state as fixed. ---*/
  if (jacLeft) roeJacobian<Dim>(interior, exterior, outward, gamma, kappa, entropyFix, jacLeft, nullptr);
}

/*--- Static, static-pressure or characteristic open-boundary states. As in
 * CEulerSolver, the exterior state is frozen in the flux Jacobian. ---*/
template <int D>
__device__ State<D> openState(Options o, const Face& face, const State<D>& s, Report* report) {
  if (face.kind == Boundary::SupersonicOutlet) return s;
  State<D> x{};
  const double gm = o.gamma - 1;
  double vn = 0, u2 = 0, alpha = 0;
  for (int d = 0; d < D; ++d) {
    const double n = -face.normal[d] / face.area;
    vn += n * s.vel[d];
    alpha += n * face.direction[d];
    u2 += s.vel[d] * s.vel[d];
  }
  const double riemann = vn + 2 * s.a / gm;
  if (face.kind == Boundary::SupersonicInlet) {
    x.p = face.value;
    x.rho = x.p / (o.gas * face.temperature);
    x.a = sqrt(o.gamma * x.p / x.rho);
    u2 = 0;
    for (int d = 0; d < D; ++d) {
      x.vel[d] = face.direction[d];
      u2 += x.vel[d] * x.vel[d];
    }
  } else if (face.kind == Boundary::Outlet) {
    if (u2 >= s.a * s.a) return s;
    x.p = face.value;
    x.rho = pow(x.p / (s.p * pow(1 / s.rho, o.gamma)), 1 / o.gamma);
    x.a = sqrt(o.gamma * x.p / x.rho);
    const double delta = riemann - 2 * x.a / gm - vn;
    u2 = 0;
    for (int d = 0; d < D; ++d) {
      x.vel[d] = s.vel[d] - delta * face.normal[d] / face.area;
      u2 += x.vel[d] * x.vel[d];
    }
  } else if (face.massFlow && !face.atWall) {
    x.rho = face.temperature;
    x.a = fmax(0.0, 0.5 * gm * (riemann - face.value * alpha));
    x.p = x.rho * x.a * x.a / o.gamma;
    u2 = face.value * face.value;
    for (int d = 0; d < D; ++d) x.vel[d] = face.value * face.direction[d];
  } else {
    const double pt = face.atWall ? s.p : face.value;
    const double tt = face.atWall ? s.p / (o.gas * s.rho) : face.temperature;
    const double h = o.gamma * o.gas * tt / gm;
    const double total = gm * (h - s.h + 0.5 * u2) + s.a * s.a;
    const double a = 1 + 0.5 * gm * alpha * alpha, b = -gm * alpha * riemann;
    const double c = 0.5 * gm * riemann * riemann - 2 * total / gm;
    const double speed = fmax(0.0, (sqrt(fmax(0.0, b * b - 4 * a * c)) - b) / (2 * a));
    u2 = fmin(speed * speed, total - 0.5 * gm * speed * speed);
    const double a2 = total - 0.5 * gm * u2;
    const double t = a2 / (o.gamma * o.gas);
    x.p = pt * pow(t / tt, o.gamma / gm);
    x.rho = x.p / (o.gas * t);
    x.a = sqrt(a2);
    for (int d = 0; d < D; ++d) x.vel[d] = sqrt(u2) * face.direction[d];
  }
  const double tke = !o.sst ? 0.0 : face.kind == Boundary::SupersonicInlet ?
                     1.5 * u2 * face.turb[0] * face.turb[0] : o.scalarInf[0];
  x.h = x.p / (gm * x.rho) + 0.5 * u2 + x.p / x.rho + tke;
  if (!(x.rho > 0 && x.p > 0 && u2 >= 0 && isfinite(x.h))) atomicExch(&report->failed, 1);
  return x;
}

template <int D>
__device__ void thermalWall(Options o, const Face& face, const State<D>* state, const double* eddy,
                            double& energy, double* jac) {
  const auto& s = state[face.node];
  if (face.kind == Boundary::HeatFlux) {
    energy -= face.value * face.area;
    return;
  }
  const bool fixed = face.kind == Boundary::Temperature;
  const auto& sample = fixed ? state[face.neighbor] : s;
  double transfer = face.value;
  if (fixed) {
    const double cp = o.gamma * o.gas / (o.gamma - 1);
    transfer = cp * (o.mu / o.pr + (eddy ? eddy[face.node] / o.prt : 0)) / face.normalDistance;
  }
  transfer *= face.area;
  energy += transfer * (sample.p / (o.gas * sample.rho) - face.temperature);
  if (!jac) return;
  const double factor = transfer / s.rho, invCv = (o.gamma - 1) / o.gas;
  double speed2 = 0;
  for (int d = 0; d < D; ++d) {
    speed2 += s.vel[d] * s.vel[d];
    if (!fixed) jac[d + 1] -= factor * invCv * s.vel[d];
  }
  jac[0] += factor * (0.5 * invCv * speed2 - face.temperature);
  jac[D + 1] += factor * invCv;
}

/*--- Apply BC_Sym_Plane after adding all weak boundary fluxes. Use the
 * corrected symmetry unit normal where multiple walls meet. ---*/
template <int Dim>
__device__ inline void projectWall(const double* unit, double* vector) {
  double normal = 0.0;
  for (int d = 0; d < Dim; ++d) normal += vector[d + 1] * unit[d];
  for (int d = 0; d < Dim; ++d) vector[d + 1] -= normal * unit[d];
}

}  // namespace su2gpu
