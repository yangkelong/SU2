/*!
 * \file resident_init.hpp
 * \brief Host initialization policy for the resident CUDA flow solver.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include "../../../Common/include/geometry/CGeometry.hpp"

namespace su2gpu {
// Only skip host sweeps when the GPU initializes both SST and flow gradients.
// Keep the normal path for restart, coupled and nonuniform initial conditions.
// Use config-wide predicates so MPI ranks agree even with no local wall faces.
inline bool ResidentSSTStartup(const CConfig& c, const CGeometry& g) {
  const auto fluid = c.GetKind_FluidModel();
  if (fluid != STANDARD_AIR && fluid != IDEAL_GAS) return false;
  return g.deviceWall && c.GetCudaFlow() && c.GetKind_Solver() == MAIN_SOLVER::RANS &&
         c.GetKind_Turb_Model() == TURB_MODEL::SST && c.GetKind_Trans_Model() == TURB_TRANS_MODEL::NONE &&
         c.GetKind_Species_Model() == SPECIES_MODEL::NONE && !c.GetRestart() && !c.GetRestart_Flow() &&
         c.GetTime_Marching() == TIME_MARCHING::STEADY && !c.GetMultizone_Problem() && !c.GetnMGLevels() &&
         !c.GetContinuous_Adjoint() && !c.GetDiscrete_Adjoint() && !c.GetFixed_CL_Mode() &&
         !c.GetSubsonicEngine() && !c.GetnMarker_EngineInflow() && !c.GetnMarker_EngineExhaust() &&
         !c.GetnMarker_ActDiskInlet() && !c.GetnMarker_ActDiskOutlet() && !c.GetInlet_Profile_From_File() &&
         !c.GetnMarker_Periodic() && c.GetKind_RoeLowDiss() == NO_ROELOWDISS &&
         c.GetKind_HybridRANSLES() == NO_HYBRIDRANSLES && !c.GetReconstructionGradientRequired() &&
         c.GetKind_ConvNumScheme_Flow() == SPACE_UPWIND && c.GetKind_Upwind_Flow() == UPWIND::ROE;
}
}  // namespace su2gpu
