/*!
 * \file CEulerGPU.cpp
 * \brief Pack the SU2 mesh once and publish only reduced Euler diagnostics between output events.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "../../include/solvers/CEulerGPU.hpp"
#include "../../include/solvers/CEulerSolver.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>

namespace {
void CheckOptions(const CConfig* c) {
  for (unsigned f = 0; f < c->GetnVolumeOutputFiles(); ++f)
    if (!c->GetVolumeOutputFrequency(f))
      SU2_MPI::Error("CUDA_FLOW requires positive OUTPUT_WRT_FREQ values.", CURRENT_FUNCTION);
  const auto scheme = c->GetKind_TimeIntScheme_Flow();
  if (scheme != EULER_EXPLICIT && scheme != EULER_IMPLICIT)
    SU2_MPI::Error("CUDA_FLOW requires TIME_DISCRE_FLOW= EULER_EXPLICIT or EULER_IMPLICIT.", CURRENT_FUNCTION);
  if (scheme == EULER_IMPLICIT &&
      (c->GetKind_Linear_Solver() != FGMRES || c->GetKind_Linear_Solver_Prec() != JACOBI ||
       c->GetKind_Linear_Solver_Inner() != LINEAR_SOLVER_INNER::NONE || !c->GetLinear_Solver_Iter() ||
       c->GetLinear_Solver_Iter() > 32))
    SU2_MPI::Error("Implicit CUDA_FLOW requires FGMRES, JACOBI, no inner solver and 1-32 linear steps.", CURRENT_FUNCTION);
  if (c->GetKind_ConvNumScheme_Flow() != SPACE_UPWIND || c->GetKind_Upwind_Flow() != UPWIND::ROE ||
      c->GetMUSCL_Flow() || c->GetMUSCLRamp() || c->GetKind_RoeLowDiss() != NO_ROELOWDISS ||
      c->Low_Mach_Preconditioning() || c->Low_Mach_Correction())
    SU2_MPI::Error("CUDA_FLOW requires standard ROE with MUSCL_FLOW= NO and no low-Mach options.", CURRENT_FUNCTION);
  if (c->GetKind_FluidModel() != STANDARD_AIR && c->GetKind_FluidModel() != IDEAL_GAS)
    SU2_MPI::Error("CUDA_FLOW requires STANDARD_AIR or IDEAL_GAS.", CURRENT_FUNCTION);
  if (c->GetCFL_Adapt() || c->GetnMGLevels() || c->GetDynamic_Grid() || c->GetDeform_Mesh() ||
      c->GetRampMotionFrame() || c->GetRampOutflow() || c->GetBoolTurbomachinery() || c->GetFixed_CL_Mode() ||
      c->GetNewtonKrylov() || c->GetOutlierMitigationParam()[0] < c->GetnInner_Iter())
    SU2_MPI::Error("CUDA_FLOW requires a fixed grid, fixed CFL and incidence, MGLEVEL= 0, no outlier mitigation "
                   "or Newton-Krylov.", CURRENT_FUNCTION);
  if (c->GetAxisymmetric() || c->GetGravityForce() || c->GetBody_Force() || c->GetVorticityConfinement() ||
      c->GetWind_Gust() || c->GetRotating_Frame() || c->GetWeakly_Coupled_Heat() || c->GetHeatSource() ||
      c->GetPyCustomSource() || c->GetVerification_Solution() != VERIFICATION_SOLUTION::NONE ||
      c->GetKind_Turb_Model() != TURB_MODEL::NONE || c->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE ||
      c->GetKind_Species_Model() != SPECIES_MODEL::NONE || c->GetKind_RadiationModel() != RADIATION_MODEL::NONE)
    SU2_MPI::Error("CUDA_FLOW does not support source terms, verification solutions or coupled models.", CURRENT_FUNCTION);
  if (c->GetEquivArea() || c->GetInvDesign_Cp() || c->GetnMarker_Analyze() || !c->GetCustomOutputs().empty())
    SU2_MPI::Error("CUDA_FLOW cannot provide live fields for inverse design, analysis or custom outputs.", CURRENT_FUNCTION);
}
}  // namespace

CEulerGPU::CEulerGPU(CSolver* solver, CGeometry* geometry, CConfig* config)
    : flow(*static_cast<CEulerSolver*>(solver)), geometry(geometry), config(config) {
  CheckOptions(config);
  config->SetGlobalParam(config->GetKind_Solver(), RUNTIME_FLOW_SYS);
  const unsigned dim = geometry->GetnDim();
  if ((dim != 2 && dim != 3) || geometry->GetnPoint() != geometry->GetnPointDomain() ||
      !geometry->GetnPoint() || !geometry->GetnEdge() || geometry->GetnPoint() >= UINT_MAX ||
      geometry->GetnEdge() > INT_MAX)
    SU2_MPI::Error("CUDA_FLOW requires a nonempty 2D/3D mesh without halos and with 32-bit indices.", CURRENT_FUNCTION);

  su2gpu::Options o{};
  o.points = geometry->GetnPoint();
  o.edges = geometry->GetnEdge();
  o.monitors = config->GetnMarker_Monitoring();
  o.steps = config->GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT ? config->GetLinear_Solver_Iter() : 0;
  o.gamma = config->GetGamma();
  o.kappa = config->GetRoe_Kappa();
  o.entropy = config->GetEntropyFix_Coeff();
  o.cfl = config->GetCFL(MESH_0);
  o.dtMax = config->GetMax_DeltaTime();
  if (!(o.cfl > 0 && o.dtMax > 0))
    SU2_MPI::Error("CUDA_FLOW requires a positive CFL and maximum time step.", CURRENT_FUNCTION);
  o.maxUpdate = config->GetMaxUpdateFractionFlow();
  o.tolerance = config->GetLinear_Solver_Error();
  o.epsilon = EPS;
  o.rhoInf = flow.GetDensity_Inf();
  o.pInf = flow.GetPressure_Inf();
  for (unsigned d = 0; d < dim; ++d) o.velInf[d] = flow.GetVelocity_Inf(d);
  o.forceRef = flow.GetAeroCoeffsReferenceForce();
  o.lengthRef = config->GetRefLength();
  o.cosAlpha = cos(config->GetAoA() * PI_NUMBER / 180.0);
  o.sinAlpha = sin(config->GetAoA() * PI_NUMBER / 180.0);
  o.cosBeta = cos(config->GetAoS() * PI_NUMBER / 180.0);
  o.sinBeta = sin(config->GetAoS() * PI_NUMBER / 180.0);

  su2gpu::Mesh mesh;
  mesh.edges.resize(o.edges);
  for (unsigned e = 0; e < o.edges; ++e) {
    auto& edge = mesh.edges[e];
    edge.left = geometry->edges->GetNode(e, 0);
    edge.right = geometry->edges->GetNode(e, 1);
    std::copy_n(geometry->edges->GetNormal(e), dim, edge.normal);
  }
  mesh.volume.resize(o.points);
  mesh.row.resize(o.points + 1);
  mesh.incident.reserve(2ul * o.edges);
  for (unsigned i = 0; i < o.points; ++i) {
    mesh.volume[i] = geometry->nodes->GetVolume(i);
    if (!(mesh.volume[i] > 0)) SU2_MPI::Error("CUDA_FLOW requires positive control volumes.", CURRENT_FUNCTION);
    for (unsigned j = 0; j < geometry->nodes->GetnPoint(i); ++j) {
      const int e = geometry->nodes->GetEdge(i, j);
      mesh.incident.push_back(mesh.edges[e].left == i ? e + 1 : -(e + 1));
    }
    mesh.row[i + 1] = mesh.incident.size();
  }

  monitoring.assign(geometry->GetnMarker(), -1);
  mesh.boundary.resize(o.points + 1);
  for (unsigned m = 0; m < geometry->GetnMarker(); ++m) {
    const auto kind = config->GetMarker_All_KindBC(m);
    if (kind != EULER_WALL && kind != SYMMETRY_PLANE && kind != FAR_FIELD)
      SU2_MPI::Error("CUDA_FLOW supports only Euler wall, symmetry and far-field boundaries.", CURRENT_FUNCTION);
    if (kind == EULER_WALL && config->GetMarker_All_Monitoring(m)) {
      if (!(o.forceRef > 0 && o.lengthRef > 0))
        SU2_MPI::Error("CUDA_FLOW needs positive force and length references for monitored walls.", CURRENT_FUNCTION);
      for (unsigned a = 0; a < o.monitors; ++a) {
        if (config->GetMarker_Monitoring_TagBound(a) == config->GetMarker_All_TagBound(m)) {
          monitoring[m] = a;
          break;  // Match FindMonitoringIndex for repeated objective markers.
        }
      }
    }
    for (unsigned long v = 0; v < geometry->GetnVertex(m); ++v) {
      auto* vertex = geometry->vertex[m][v];
      su2gpu::Face face{};
      face.node = vertex->GetNode();
      face.monitor = monitoring[m];
      face.wall = kind != FAR_FIELD;
      std::copy_n(vertex->GetNormal(), dim, face.normal);
      std::copy_n(geometry->nodes->GetCoord(face.node), dim, face.coord);
      if (face.wall) {
        const auto& normals = geometry->symmetryNormals[m];
        const auto corrected = normals.find(v);
        const double area = sqrt(std::inner_product(face.normal, face.normal + dim, face.normal, 0.0));
        if (corrected == normals.end() && !(area > 0))
          SU2_MPI::Error("CUDA_FLOW encountered a wall without a normal.", CURRENT_FUNCTION);
        for (unsigned d = 0; d < dim; ++d)
          face.unit[d] = corrected == normals.end() ? face.normal[d] / area : corrected->second[d];
      }
      if (face.monitor >= 0) {
        const auto origin = config->GetRefOriginMoment(face.monitor);
        for (unsigned d = 0; d < dim; ++d) face.arm[d] = (face.coord[d] - origin[d]) / o.lengthRef;
      }
      ++mesh.boundary[face.node + 1];
      mesh.faces.push_back(face);
    }
  }
  if (mesh.faces.size() >= UINT_MAX) SU2_MPI::Error("Too many CUDA_FLOW boundary vertices.", CURRENT_FUNCTION);
  o.faces = mesh.faces.size();
  std::partial_sum(mesh.boundary.begin(), mesh.boundary.end(), mesh.boundary.begin());
  std::stable_sort(mesh.faces.begin(), mesh.faces.end(), [](const auto& a, const auto& b) { return a.node < b.node; });

  loads.resize(o.monitors + 1);
  dt.resize(o.points);
  device = su2gpu::MakeEuler(dim, mesh, o, flow.GetNodes()->GetSolution().data());
  std::cout << "CUDA resident Euler (" << dim << "D, " << o.points << " points, " << o.edges << " edges, "
            << (o.steps ? "implicit FGMRES/Jacobi" : "explicit") << ")" << std::endl;
}

void CEulerGPU::Step() {
  su2gpu::Report r{};
  device->Step(r, loads.data());
  if (r.failed)
    SU2_MPI::Error("CUDA_FLOW encountered an invalid state, residual or linear solve. Check the mesh and reduce CFL.",
                   CURRENT_FUNCTION);
  for (unsigned v = 0; v < geometry->GetnDim() + 2u; ++v) {
    flow.Residual_RMS[v] = r.rms[v];
    flow.Residual_Max[v] = r.maximum[v];
    flow.Point_Max[v] = geometry->nodes->GetGlobalIndex(r.location[v]);
    for (unsigned d = 0; d < geometry->GetnDim(); ++d)
      flow.Point_Max_Coord(v, d) = geometry->nodes->GetCoord(r.location[v], d);
  }
  flow.Min_Delta_Time = r.dtMin;
  flow.Max_Delta_Time = r.dtMax;
  flow.SetCFL_Local_Stats(config->GetCFL(MESH_0));
  if (config->GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT) {
    flow.SetIterLinSolver(r.linearSteps);
    flow.SetResLinSolver(r.linearResidual);
  }

  const auto publish = [](auto& c, const su2gpu::Loads& a, auto at) {
    at(c.CD) = a.drag;
    at(c.CL) = a.lift;
    at(c.CSF) = a.side;
    at(c.CEff) = a.efficiency;
    at(c.CFx) = a.force[0];
    at(c.CFy) = a.force[1];
    at(c.CFz) = a.force[2];
    at(c.CMx) = a.moment[0];
    at(c.CMy) = a.moment[1];
    at(c.CMz) = a.moment[2];
    at(c.CoPx) = a.center[0];
    at(c.CoPy) = a.center[1];
    at(c.CoPz) = a.center[2];
    at(c.CT) = a.thrust;
    at(c.CQ) = a.torque;
    at(c.CMerit) = a.merit;
  };
  publish(flow.TotalCoeff, loads.back(), [](auto& x) -> auto& { return x; });
  flow.AllBoundInvCoeff = flow.TotalCoeff;
  for (unsigned i = 0; i + 1 < loads.size(); ++i) {
    auto at = [i](auto* x) -> auto& { return x[i]; };
    publish(flow.SurfaceCoeff, loads[i], at);
    publish(flow.SurfaceInvCoeff, loads[i], at);
  }
  for (unsigned m = 0; m < monitoring.size(); ++m)
    if (monitoring[m] >= 0) publish(flow.InvCoeff, loads[monitoring[m]], [m](auto* x) -> auto& { return x[m]; });
}

void CEulerGPU::PrepareOutput(CSolver** solvers, bool final) {
  const auto iter = config->GetInnerIter();
  bool write = final;
  for (unsigned f = 0; f < config->GetnVolumeOutputFiles(); ++f) {
    const auto freq = config->GetVolumeOutputFrequency(f);
    if (iter && iter % freq == 0) write = true;
  }
  if (!write) return;

  auto* nodes = flow.GetNodes();
  device->Download(nodes->GetSolution().data(), &flow.LinSysRes[0], dt.data());
  for (unsigned i = 0; i < dt.size(); ++i) nodes->SetDelta_Time(i, dt[i]);
  /*--- Refresh derived fields for SU2's existing output writers only. ---*/
  flow.Preprocessing(geometry, solvers, config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  const double q = flow.GetReferenceDynamicPressure();
  for (unsigned m = 0; m < geometry->GetnMarker(); ++m) {
    if (config->GetMarker_All_KindBC(m) != EULER_WALL) continue;
    for (unsigned long v = 0; v < geometry->GetnVertex(m); ++v) {
      const auto i = geometry->vertex[m][v]->GetNode();
      flow.CPressure[m][v] = (nodes->GetPressure(i) - flow.GetPressure_Inf()) / q;
    }
  }
}
