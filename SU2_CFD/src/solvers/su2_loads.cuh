/*!
 * \file su2_loads.cuh
 * \brief Pressure loads and aerodynamic coefficients for stationary Euler flow.
 * \version 8.6.0 "Harrier"
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

namespace su2gpu {

/*--- Mirror CStaticOverset::WallWeight::Add. The surface quadrature supplies
 * integrated moments, which cannot in general be computed using face.coord
 * and the integrated force (e.g. on a warped MIXSUR panel). ---*/
template <int D>
__device__ inline void addMixsurLoads(const Options& o, const Face& face, const MixsurWeight& w,
                                      double pressure, const double* traction, Loads* loads) {
  if (!w.area) return;
  double shear[D]{};
  if (traction && face.area > 0) {
    // wallStress returns tau * N / forceRef. Keep only its tangential part
    // per unit native area before applying the independent MIXSUR weights.
    double normal = 0;
    for (int d = 0; d < D; ++d) normal += traction[d] * face.normal[d];
    normal /= face.area * face.area;
    for (int d = 0; d < D; ++d) shear[d] = (traction[d] - face.normal[d] * normal) / face.area;
  }
  double moment[3]{}, center[3]{}, force[D];
  for (int d = 0; d < D; ++d) {
    force[d] = pressure * w.normal[d] + shear[d] * w.area;
    for (int k = 0; k < D; ++k) {
      if (k == d) continue;
      const int axis = 3 - d - k;
      const double sign = (k + 1) % 3 == d ? 1.0 : -1.0;
      const double product = pressure * w.tensor[d][k] + shear[d] * w.first[k];
      const double origin = face.coord[k] - o.lengthRef * face.arm[k];
      moment[axis] += sign * (product - origin * force[d]) / o.lengthRef;
      if constexpr (D == 2) center[k] = product;
      else if (axis == 1) center[d] = -product;
    }
  }
  for (int target = 0; target < 2; ++target) {
    Loads& load = loads[target == 0 ? static_cast<unsigned>(face.monitor) : o.monitors];
    for (int d = 0; d < D; ++d) {
      atomicAdd(&load.force[d], force[d]);
      if (D == 2 || d != 1) atomicAdd(&load.center[d], center[d]);
    }
    for (int d = D == 2 ? 2 : 0; d < 3; ++d) atomicAdd(&load.moment[d], moment[d]);
  }
}

/*--- Mirror CFVMFlowSolverBase::Pressure_Forces using the updated primitive states.
 * Zero the monitor slots and the trailing aggregate slot before each launch. ---*/
template <int D>
__global__ void sumLoads(Options o, const Face* faces, const State<D>* states, Loads* loads, const double* traction,
                         const MixsurWeight* mixsur) {
  static_assert(D == 2 || D == 3);
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= o.faces) return;
  const Face& face = faces[index];
  if (face.monitor < 0) return;

  /*--- Group 0 is total, group 1 is pressure and group 2 is viscous. ---*/
  loads += blockIdx.y * (o.monitors + 1);
  const double pressure = blockIdx.y == 2 ? 0.0 : -(states[face.node].p - o.pInf) / o.forceRef;
  const double* shear = traction && face.noSlip && blockIdx.y != 1 ? traction + size_t(index) * D : nullptr;
  if (mixsur) {
    addMixsurLoads<D>(o, face, mixsur[index], pressure, shear, loads);
    return;
  }
  const double fx = pressure * face.normal[0] + (shear ? shear[0] : 0.0);
  const double fy = pressure * face.normal[1] + (shear ? shear[1] : 0.0);

  /*--- The moment arm already includes 1/RefLength. SU2 stores separate
   * center-of-pressure numerators using absolute, unscaled coordinates. ---*/
  for (int target = 0; target < 2; ++target) {
    Loads& load = loads[target == 0 ? static_cast<unsigned>(face.monitor) : o.monitors];
    atomicAdd(&load.force[0], fx);
    atomicAdd(&load.force[1], fy);
    atomicAdd(&load.moment[2], fy * face.arm[0] - fx * face.arm[1]);
    if constexpr (D == 2) {
      atomicAdd(&load.center[0], fy * face.coord[0]);
      atomicAdd(&load.center[1], fx * face.coord[1]);
    } else {
      const double fz = pressure * face.normal[2] + (shear ? shear[2] : 0.0);
      atomicAdd(&load.force[2], fz);
      atomicAdd(&load.moment[0], fz * face.arm[1] - fy * face.arm[2]);
      atomicAdd(&load.moment[1], fx * face.arm[2] - fz * face.arm[0]);
      atomicAdd(&load.center[0], -fx * face.coord[2]);
      atomicAdd(&load.center[2], -fz * face.coord[0]);
    }
  }
}

/*--- Project onto wind axes only after all contributions have been accumulated.
 * Nonlinear ratios are formed from the totals, as in AccumulateTotalCoeffs. ---*/
template <int D>
__global__ void finishLoads(Options o, Loads* loads) {
  static_assert(D == 2 || D == 3);
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (o.monitors + 1) * (o.viscous ? 3 : 1)) return;
  Loads& load = loads[index];
  const double fx = load.force[0], fy = load.force[1];
  if constexpr (D == 2) {
    load.drag = fx * o.cosAlpha + fy * o.sinAlpha;
    load.lift = -fx * o.sinAlpha + fy * o.cosAlpha;
    load.side = 0.0;
    load.thrust = -fx;
  } else {
    const double fz = load.force[2];
    load.drag = fx * o.cosAlpha * o.cosBeta + fy * o.sinBeta + fz * o.sinAlpha * o.cosBeta;
    load.lift = -fx * o.sinAlpha + fz * o.cosAlpha;
    load.side = -fx * o.sinBeta * o.cosAlpha + fy * o.cosBeta - fz * o.sinBeta * o.sinAlpha;
    load.thrust = -fz;
  }
  load.torque = -load.moment[2];
  load.efficiency = load.lift / (load.drag + o.epsilon);
  load.merit = load.thrust / (load.torque + o.epsilon);
}

}  // namespace su2gpu
