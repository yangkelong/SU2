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

/*--- Apply BC_Sym_Plane after adding all weak boundary fluxes. Use the
 * corrected symmetry unit normal where multiple walls meet. ---*/
template <int Dim>
__device__ inline void projectWall(const double* unit, double* vector) {
  double normal = 0.0;
  for (int d = 0; d < Dim; ++d) normal += vector[d + 1] * unit[d];
  for (int d = 0; d < Dim; ++d) vector[d + 1] -= normal * unit[d];
}

}  // namespace su2gpu
