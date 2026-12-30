/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#include "../../include/solvers/CNEMOGPU.hpp"
#include "../../include/output/CFlowOutput.hpp"
#include "../../include/solvers/CNEMOEulerSolver.hpp"
#include "../../include/solvers/CFVMFlowSolverBase.inl"
#include "../../include/fluid/CSU2TCLib.hpp"
#ifdef HAVE_MPP
#include "../../include/fluid/CMutationTCLib.hpp"
#include "../../include/fluid/cuda/NEMOMutation.hpp"
#endif
#include "../../include/variables/CNEMONSVariable.hpp"
#include "nemo_device.hpp"
#include <climits>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <tuple>
#include "nemo_partition.hpp"

namespace {
using namespace su2gpu::nemo;

Flux Scheme(const CConfig& config) {
  if (config.GetKind_ConvNumScheme_Flow() == SPACE_CENTERED && config.GetKind_Centered_Flow() == CENTERED::LAX)
    return Flux::Lax;
  if (config.GetKind_ConvNumScheme_Flow() == SPACE_UPWIND) {
    switch (config.GetKind_Upwind_Flow()) {
      case UPWIND::AUSM: return Flux::Ausm;
      case UPWIND::AUSMPLUSUP2: return Flux::PlusUp2;
      case UPWIND::AUSMPLUSM: return Flux::PlusM;
      case UPWIND::ROE: return Flux::Roe;
      case UPWIND::MSW: return Flux::Msw;
      default: break;
    }
  }
  SU2_MPI::Error("CUDA NEMO requires AUSM, AUSMPLUSUP2, AUSMPLUSM, ROE, MSW or LAX-FRIEDRICH.", CURRENT_FUNCTION);
  return Flux::Ausm;
}

// CNEMOEulerSolver initializes CSysMatrix with allow_quant=false. Match its
// interpretation of Q_* even in an all-device build, keeping FP64 blocks.
unsigned short EffectivePreconditioner(unsigned short selection) {
  switch (selection) {
    case Q_IDENTITY: return IDENTITY;
    case Q_JACOBI: return JACOBI;
    case Q_LU_SGS: return LU_SGS;
    default: return selection;
  }
}

void CheckFlow(const CConfig& c, const CGeometry& mesh, const CSolver& flow) {
  const char* count = std::getenv("SU2_CUDA_GPUS");
  if (count && std::string(count) != "1")
    SU2_MPI::Error("CUDA NEMO uses one GPU per MPI rank. Launch one rank per GPU.", CURRENT_FUNCTION);
  const auto ns = c.GetnSpecies(), dim = mesh.GetnDim();
  const bool supportedGas = (c.GetGasModel() == "ARGON" && ns == 1) || (c.GetGasModel() == "N2" && ns == 2) ||
                            (c.GetGasModel() == "AIR-5" && ns == 5) || (c.GetGasModel() == "AIR-7" && ns == 7);
  bool compatible = supportedGas && c.GetKind_FluidModel() == SU2_NONEQ;
#ifdef HAVE_MPP
  if (c.GetKind_FluidModel() == MUTATIONPP)
    compatible = ns && ns <= maxSpecies && flow.GetnPrimVar() <= CNEMOEulerVariable::MAXNVAR;
#endif
  if (!compatible || (dim != 2 && dim != 3) ||
      c.GetRef_NonDim() != DIMENSIONAL || c.GetSystemMeasurements() != SI ||
      flow.GetnVar() != ns + dim + 2 || flow.GetnPrimVar() != ns + dim + (c.GetViscous() ? 10 : 8))
    SU2_MPI::Error("CUDA NEMO requires SU2_NONEQ or a supported Mutation++ mixture in 2D/3D and dimensional SI units.", CURRENT_FUNCTION);
  const bool implicit = c.GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT;
  if (implicit || c.GetNewtonKrylov()) {
    const auto* schedule = std::getenv("SU2_CUDA_LU_SGS");
    const auto method = c.GetNewtonKrylov() ? (c.GetNewtonKrylovIntParam()[3] ? FGCRODR : FGMRES)
                                            : c.GetKind_Linear_Solver();
    const auto prec = EffectivePreconditioner(c.GetKind_Linear_Solver_Prec());
    const auto steps = c.GetLinear_Solver_Iter();
    const auto window = (method == RESTARTED_FGMRES || method == FGCRODR) ? std::min(steps, c.GetLinear_Solver_Restart_Frequency()) : steps;
    const bool arnoldi = method == FGMRES || method == RESTARTED_FGMRES || method == FGCRODR;
    if ((!arnoldi && method != BCGSTAB && method != CONJUGATE_GRADIENT && method != SMOOTHER) ||
        (prec != LU_SGS && prec != JACOBI && prec != IDENTITY && prec != ILU && prec != LINELET) ||
        !window || (method == FGCRODR && window > 200) || (arnoldi && window > 1000) || steps > USHRT_MAX ||
        !(c.GetLinear_Solver_Error() >= 0 && c.GetLinear_Solver_Error() < 1) ||
        !(c.GetMaxUpdateFractionFlow() > 0) || (prec == LU_SGS && schedule && std::string(schedule) != "LEVEL"))
      SU2_MPI::Error("Implicit CUDA NEMO requires FGMRES, RESTARTED_FGMRES (window 1..1000), FGCRODR (window 1..200), BCGSTAB, "
                     "CONJUGATE_GRADIENT or SMOOTHER with NONE, JACOBI, ILU(k), LINELET or LU_SGS (LEVEL), "
                     "1..65535 steps, 0 <= tolerance < 1 (zero requests fixed iterations) and positive MAX_UPDATE_FLOW.",
                     CURRENT_FUNCTION);
  }
  if (c.GetNewtonKrylov()) {
    const auto ip = c.GetNewtonKrylovIntParam();
    const auto dp = c.GetNewtonKrylovDblParam();
    if (!(dp[3] > 0.) || (implicit && ip[1] && (!(dp[1] >= 0.) || ip[1] > 1000)) ||
        (implicit && (ip[0] || dp[0] < 0.) && c.GetLinear_Solver_Iter() > 1000))
      SU2_MPI::Error("NEMO Newton-Krylov needs positive difference step and at most 1000 inner iterations.", CURRENT_FUNCTION);
  }
  const bool steady = !c.GetTime_Domain();
  const auto time = c.GetTime_Marching();
  const bool dual = !steady && (time == TIME_MARCHING::DT_STEPPING_1ST ||
                                 time == TIME_MARCHING::DT_STEPPING_2ND) &&
                    (c.GetDelta_UnstTimeND() > 0 || c.GetUnst_CFL() > 0);
  const bool local = ((steady && time == TIME_MARCHING::STEADY) || dual) &&
                     c.GetCFL(MESH_0) > 0 && c.GetMax_DeltaTime() > 0;
  const bool physical = !steady && c.GetTime_Marching() == TIME_MARCHING::TIME_STEPPING &&
                        c.GetnInner_Iter() == 1 && (c.GetDelta_UnstTimeND() > 0 || c.GetUnst_CFL() > 0);
  const auto scheme = c.GetKind_TimeIntScheme_Flow();
  if ((!local && !physical) || (!implicit && scheme != EULER_EXPLICIT && scheme != CLASSICAL_RK4_EXPLICIT &&
                                scheme != RUNGE_KUTTA_EXPLICIT) || c.GetnRKStep() == 0)
    SU2_MPI::Error("CUDA NEMO requires Euler or RK integration, steady or unsteady.", CURRENT_FUNCTION);
  if (c.GetMUSCL_Flow()) {
    const auto method = c.GetKind_Gradient_Method(), recon = c.GetKind_Gradient_Method_Recon();
    if ((method != GREEN_GAUSS && method != WEIGHTED_LEAST_SQUARES) ||
        (recon != GREEN_GAUSS && recon != WEIGHTED_LEAST_SQUARES && recon != LEAST_SQUARES))
      SU2_MPI::Error("CUDA NEMO requires Green-Gauss or least-squares reconstruction.", CURRENT_FUNCTION);
  }
  if (c.GetDynamic_Grid() || c.GetDeform_Mesh() || (c.GetAxisymmetric() && dim != 2) || c.GetWall_Functions() || c.GetBody_Force() ||
      c.GetVorticityConfinement() || c.GetFixed_CL_Mode() || c.GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE ||
      c.GetRotating_Frame() || c.GetWind_Gust() || c.GetPyCustomSource() ||
      c.GetWeakly_Coupled_Heat() || c.GetHeatSource() || c.GetKind_RadiationModel() != RADIATION_MODEL::NONE ||
      c.GetVerification_Solution() != VERIFICATION_SOLUTION::NONE || c.GetKind_Turb_Model() != TURB_MODEL::NONE)
    SU2_MPI::Error("CUDA NEMO requires static geometry and no auxiliary physics.", CURRENT_FUNCTION);
  if (!mesh.GetnPointDomain() || mesh.GetnPoint() > INT_MAX ||
      !mesh.GetnEdge() || mesh.GetnEdge() > INT_MAX)
    SU2_MPI::Error("CUDA NEMO requires a nonempty local mesh with 32-bit point and edge indices.", CURRENT_FUNCTION);
  for (unsigned m = 0; m < mesh.GetnMarker(); ++m) {
    const auto kind = c.GetMarker_All_KindBC(m);
    // Only BC_IsothermalCatalytic_Wall supplies a complete species/energy flux.
    // Do not silently accept a prescribed heat flux or Maxwell slip with catalysis.
    if (c.GetCatalytic_Wall(m) && (!c.GetViscous() || kind != ISOTHERMAL))
      SU2_MPI::Error("CUDA NEMO requires an isothermal viscous wall for CATALYTIC_WALL on " +
                     c.GetMarker_All_TagBound(m), CURRENT_FUNCTION);
    if (kind == SYMMETRY_PLANE || kind == INTERNAL_BOUNDARY || kind == SEND_RECEIVE) continue;
    if (kind == PERIODIC_BOUNDARY) {
      if (flow.HasPeriodicRotation(c))
        SU2_MPI::Error("Rotational boundaries require species-aware vector rotation.", CURRENT_FUNCTION);
      continue;
    }
    if (c.GetViscous() && (kind == ISOTHERMAL || kind == HEAT_FLUX || kind == SMOLUCHOWSKI_MAXWELL)) {
      if (kind == ISOTHERMAL && c.GetCatalytic_Wall(m) && !c.GetSupercatalytic_Wall() && implicit)
        SU2_MPI::Error("NEMO partially catalytic walls require explicit time integration.", CURRENT_FUNCTION);
      if (c.GetIonization() && kind != HEAT_FLUX)
        SU2_MPI::Error("NEMO does not support IONIZATION=YES with a temperature wall.", CURRENT_FUNCTION);
      continue;
    }
    if (kind != EULER_WALL && kind != FAR_FIELD && kind != OUTLET_FLOW &&
        kind != SUPERSONIC_INLET && kind != SUPERSONIC_OUTLET)
      SU2_MPI::Error("Unsupported CUDA NEMO boundary on " + c.GetMarker_All_TagBound(m), CURRENT_FUNCTION);
  }
}

// The prescribed right state is constant in time. Construct it once with the same
// native thermochemistry and Mach normalization as BC_Supersonic_Inlet.
Exterior ExteriorState(CNEMOEulerVariable& node, unsigned ns, unsigned dim) {
  Exterior state{};
  std::copy_n(node.GetPrimitive(0), ns + dim + 8, state.prim);
  std::copy_n(node.GetEve(0), ns, state.eve);
  std::copy_n(node.GetSolution(0), ns + dim + 2, state.cons);
  return state;
}

Exterior Inlet(const CConfig& config, unsigned marker, unsigned dim) {
  const auto tag = config.GetMarker_All_TagBound(marker);
  const auto t = config.GetInlet_Temperature(tag), p = config.GetInlet_Pressure(tag);
  const auto tv = config.GetInlet_Temperature_ve() == 0 ? t : config.GetInlet_Temperature_ve();
  const auto* velocity = config.GetInlet_Velocity(tag);
  const auto* y = config.GetInlet_MassFrac();
  const auto ns = config.GetnSpecies();
  if (!(t > 0 && tv > 0 && p > 0) || !y || *std::min_element(y, y + ns) < 0 ||
      std::abs(std::accumulate(y, y + ns, 0.) - 1.) > 1.e-10)
    SU2_MPI::Error("Invalid CUDA NEMO inlet state on " + tag, CURRENT_FUNCTION);
  std::unique_ptr<CNEMOGas> model;
#ifdef HAVE_MPP
  if (config.GetKind_FluidModel() == MUTATIONPP)
    model = std::make_unique<CMutationTCLib>(&config, dim);
  else
#endif
    model = std::make_unique<CSU2TCLib>(&config, dim, false);
  auto& gas = *model;
  gas.SetTDStatePTTv(p, y, t, tv);
  const double a = gas.ComputeSoundSpeed();
  double mach[3]{};
  for (unsigned d = 0; d < dim; ++d) mach[d] = velocity[d] / a;
  CNEMOEulerVariable inlet(p, y, mach, t, tv, 1, dim, ns + dim + 2, ns + dim + 8, ns + dim + 8, &config, &gas);
  if (inlet.SetPrimVar(0, &gas)) SU2_MPI::Error("Invalid CUDA NEMO inlet on " + tag, CURRENT_FUNCTION);
  return ExteriorState(inlet, ns, dim);
}

void PackPreconditioner(CGeometry& geometry, const CConfig& config, const Options& opts, Mesh& mesh) {
  if (opts.fill) {
    const auto& csr = geometry.GetSparsePattern(ConnectivityType::FiniteVolume, opts.fill).csr;
    mesh.fillOffsets.reserve(mesh.owned + 1);
    mesh.fillOffsets.push_back(0);
    for (size_t i = 0; i < mesh.owned; ++i) {
      for (auto j : csr.getInnerIter(i))
        if (i != j && j < mesh.owned) mesh.fillColumns.push_back(j);
      mesh.fillOffsets.push_back(mesh.fillColumns.size());
    }
  }
  if (opts.prec != Prec::Linelet) return;
  mesh.lineOffsets.push_back(0);
  mesh.onLine.resize(mesh.owned);
  for (const auto& line : geometry.GetLineletInfo(&config).linelets) {
    if (line.empty()) continue;
    for (const auto p : line) {
      if (p >= mesh.owned || mesh.onLine[p]) throw std::runtime_error("Nonlocal or repeated NEMO linelet point.");
      int incidence = 0;
      if (p != line.front()) {
        for (size_t q = mesh.offsets[p]; q < mesh.offsets[p + 1]; ++q) {
          const int id = mesh.incidence[q];
          const auto& edge = mesh.edges[std::abs(id)-1];
          if ((id > 0 ? edge.right : edge.left) == mesh.linePoints.back()) {
            incidence = id;
            break;
          }
        }
        if (!incidence) throw std::runtime_error("Missing NEMO linelet edge.");
      }
      mesh.onLine[p] = 1;
      mesh.linePoints.push_back(p);
      mesh.lineEdges.push_back(incidence);
    }
    mesh.lineOffsets.push_back(static_cast<unsigned>(mesh.linePoints.size()));
  }
}

Mesh Pack(const CGeometry& geometry, const CConfig& config, CNEMOEulerVariable& farfield, std::vector<int>& monitors) {
  const auto dim = geometry.GetnDim();
  Mesh mesh;
  const auto n = geometry.GetnPoint();
  mesh.owned = geometry.GetnPointDomain();
  mesh.volume.resize(n);
  const auto slope = config.GetKind_SlopeLimit_Flow();
  if (config.GetMUSCL_Flow() && (slope == LIMITER::SHARP_EDGES || slope == LIMITER::WALL_DISTANCE)) {
    mesh.limiterDistance.resize(n);
    for (size_t i = 0; i < n; ++i)
      mesh.limiterDistance[i] = slope == LIMITER::SHARP_EDGES ? geometry.nodes->GetSharpEdge_Distance(i) :
                                                              geometry.nodes->GetWall_Distance(i);
  }
  monitors.resize(geometry.GetnMarker(), -1);
  mesh.edges.resize(geometry.GetnEdge());
  mesh.offsets.resize(n + 1);
  mesh.boundaryOffsets.resize(n + 1);
  for (size_t i = 0; i < n; ++i) {
    mesh.volume[i] = geometry.nodes->GetVolume(i);
    if (i < mesh.owned && !(mesh.volume[i] > 0)) SU2_MPI::Error("Invalid NEMO dual volume.", CURRENT_FUNCTION);
  }
  for (size_t e = 0; e < mesh.edges.size(); ++e) {
    auto& edge = mesh.edges[e];
    edge.left = geometry.edges->GetNode(e, 0);
    edge.right = geometry.edges->GetNode(e, 1);
    std::copy_n(geometry.edges->GetNormal(e), dim, edge.normal);
    ++mesh.offsets[edge.left + 1];
    ++mesh.offsets[edge.right + 1];
  }
  // Gather each edge once at either endpoint in native edge order, including corner normals.
  std::partial_sum(mesh.offsets.begin(), mesh.offsets.end(), mesh.offsets.begin());
  auto cursor = mesh.offsets;
  mesh.incidence.resize(mesh.offsets.back());
  for (size_t e = 0; e < mesh.edges.size(); ++e) {
    const auto& edge = mesh.edges[e];
    const int id = static_cast<int>(e + 1);
    mesh.incidence[cursor[edge.left]++] = id;
    mesh.incidence[cursor[edge.right]++] = -id;
  }
  const bool coordinates = config.GetMUSCL_Flow() || config.GetViscous() || config.GetAxisymmetric();
  if (coordinates || Scheme(config) == Flux::Lax || Scheme(config) == Flux::PlusM ||
      config.GetTime_Marching() != TIME_MARCHING::TIME_STEPPING || config.GetUnst_CFL() > 0.) {
    mesh.neighbors.resize(mesh.incidence.size());
    if (coordinates) mesh.coordinates.resize(n * dim);
    for (size_t i = 0; i < n; ++i) {
      if (coordinates)
        std::copy_n(geometry.nodes->GetCoord(i), dim, mesh.coordinates.data() + dim * i);
      for (unsigned j = 0; j < geometry.nodes->GetnPoint(i); ++j) {
        const auto e = geometry.nodes->GetEdge(i, j);
        const int id = static_cast<int>(e + 1);
        mesh.neighbors[mesh.offsets[i] + j] = mesh.edges[e].left == i ? id : -id;
      }
    }
  }
  for (unsigned m = 0; m < geometry.GetnMarker(); ++m) {
    if (config.GetMarker_All_KindBC(m) == INTERNAL_BOUNDARY || config.GetMarker_All_KindBC(m) == SEND_RECEIVE ||
        config.GetMarker_All_KindBC(m) == PERIODIC_BOUNDARY) continue;
    for (size_t v = 0; v < geometry.nVertex[m]; ++v) {
      const auto i = geometry.vertex[m][v]->GetNode();
      if (i < mesh.owned) ++mesh.boundaryOffsets[i + 1];
    }
  }
  auto& offsets = mesh.boundaryOffsets;
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  cursor = offsets;
  mesh.boundaries.resize(offsets.back());
  const char* oldIndex = std::getenv("SU2_NEMO_MG_LEGACY_WALL");
  const bool legacyWall = oldIndex && std::string(oldIndex) == "1";
  // BC_Outlet uses the freestream species mode energies even when supersonic.
  mesh.exterior.push_back(ExteriorState(farfield, config.GetnSpecies(), dim));
  for (unsigned m = 0; m < geometry.GetnMarker(); ++m) {
    const auto kind = config.GetMarker_All_KindBC(m);
    if (kind == INTERNAL_BOUNDARY || kind == SEND_RECEIVE || kind == PERIODIC_BOUNDARY) {
      if (config.GetnMarker_Monitoring()) mesh.ranges.push_back({mesh.patches.size(), mesh.patches.size()});
      continue;
    }
    const bool momentum = IsMomentumBoundary(kind);
    auto origin = config.GetRefOriginMoment(0);
    if (config.GetnMarker_Monitoring() && (momentum || config.GetSolid_Wall(m)) &&
        config.GetMarker_All_Monitoring(m)) {
      monitors[m] = FindMonitoringIndex(&config, m, YES, origin);
    }
    const size_t start = mesh.points.size();
    int exterior = Boundary::wall;
    if (kind == ISOTHERMAL) exterior = Boundary::isothermal;
    if (kind == HEAT_FLUX) exterior = Boundary::heat;
    if (kind == SMOLUCHOWSKI_MAXWELL) exterior = Boundary::slip;
    if (kind == OUTLET_FLOW) exterior = Boundary::outlet;
    if (kind == SUPERSONIC_OUTLET) exterior = Boundary::extrapolate;
    if (kind == FAR_FIELD || kind == SUPERSONIC_INLET) {
      exterior = static_cast<int>(mesh.exterior.size());
      mesh.exterior.push_back(kind == FAR_FIELD ? ExteriorState(farfield, config.GetnSpecies(), dim)
                                                : Inlet(config, m, dim));
    }
    for (size_t v = 0; v < geometry.nVertex[m]; ++v) {
      auto* vertex = geometry.vertex[m][v];
      if (vertex->GetNode() >= mesh.owned) continue;
      auto& b = mesh.boundaries[cursor[vertex->GetNode()]++];
      b.exterior = exterior;
      const auto i = vertex->GetNode();
      if (monitors[m] >= 0 && geometry.nodes->GetDomain(i)) {
        SurfacePoint point{i, cursor[i] - 1, {}};
        std::copy_n(geometry.nodes->GetCoord(i), dim, point.coord);
        mesh.points.push_back(point);
      }
      if (config.GetViscous() && (exterior >= 0 || exterior <= Boundary::isothermal)) {
        b.neighbor = vertex->GetNormal_Neighbor();
        b.distance = GeometryToolbox::Distance(dim, geometry.nodes->GetCoord(vertex->GetNode()),
                                               geometry.nodes->GetCoord(b.neighbor));
        if (exterior <= Boundary::isothermal) {
          const auto tag = config.GetMarker_All_TagBound(m);
          b.catalytic = config.GetCatalytic_Wall(m);
          if (kind == HEAT_FLUX) {
            b.value = config.GetWall_HeatFlux(tag) / config.GetHeat_Flux_Ref();
            if (config.GetIntegrated_HeatFlux()) b.value /= geometry.GetSurfaceArea(&config, m);
          } else {
            b.value = config.GetIsothermal_Temperature(tag);
          }
        }
      }
      if (kind == OUTLET_FLOW) {
        // Static mesh: BC_Outlet's elevation correction is constant for each vertex.
        // CSource_NEMO does not add a momentum or energy source for GRAVITY_FORCE.
        auto pressure = config.GetOutlet_Pressure(config.GetMarker_All_TagBound(m));
        if (config.GetGravityForce()) pressure -= geometry.nodes->GetCoord(i, dim - 1) * STANDARD_GRAVITY;
        b.pressure = pressure / config.GetPressure_Ref();
      }
      for (unsigned d = 0; d < dim; ++d) b.normal[d] = -vertex->GetNormal()[d];
      if ((coordinates || config.GetnMGLevels()) && exterior == Boundary::wall) {
        const auto& normals = geometry.symmetryNormals[m];
        const auto it = normals.find(v);
        const auto area = GeometryToolbox::Norm(dim, b.normal);
        if (config.GetnMGLevels() && kind == EULER_WALL && (it != normals.end() || area >= EPS))
          b.projection = config.GetnSpecies() + (legacyWall ? 2 : 0);
        if (area < EPS && it == normals.end()) continue;
        for (unsigned d = 0; d < dim; ++d)
          b.correction[d] = it == normals.end() ? -b.normal[d] / area : it->second[d];
      }
    }
    const size_t begin = mesh.patches.size();
    // Preserve marker order, including empty/unmonitored local patches.
    for (size_t p = start; p < mesh.points.size(); p += 512) {
      SurfacePatch patch{p, std::min(p + 512, mesh.points.size()), {}, momentum,
                         config.GetViscous() && config.GetViscous_Wall(m)};
      std::copy_n(origin.data(), dim, patch.origin);
      mesh.patches.push_back(patch);
    }
    if (config.GetnMarker_Monitoring()) mesh.ranges.push_back({begin, mesh.patches.size()});
  }
  // Keep one entry per requested tag even on ranks without any local
  // vertices. A tag can correspond to several local mesh markers.
  for (unsigned a = 0; a < config.GetnMarker_Analyze(); ++a) {
    const size_t begin = mesh.analysisPatches.size();
    const size_t first = mesh.analysisPoints.size();
    for (unsigned m = 0; m < geometry.GetnMarker(); ++m) {
      if (!config.GetMarker_All_Analyze(m) ||
          config.GetMarker_All_TagBound(m) != config.GetMarker_Analyze_TagBound(a)) continue;
      for (size_t j = 0; j < geometry.nVertex[m]; ++j) {
        auto* vertex = geometry.vertex[m][j];
        const auto i = vertex->GetNode();
        if (!geometry.nodes->GetDomain(i)) continue;
        AnalysisPoint point{i, {}};
        const auto scale = CFlowOutput::GetAxiFactor(config.GetAxisymmetric(), *geometry.nodes, i, m);
        for (unsigned k = 0; k < dim; ++k) point.normal[k] = vertex->GetNormal()[k] * scale;
        mesh.analysisPoints.push_back(point);
      }
    }
    for (size_t j = first; j < mesh.analysisPoints.size(); j += 512)
      mesh.analysisPatches.push_back({j, std::min(j + 512, mesh.analysisPoints.size())});
    mesh.analysisRanges.push_back({begin, mesh.analysisPatches.size()});
  }
  su2gpu::nemo::BuildPeriodic(geometry, config, mesh);
  su2gpu::nemo::BuildPartition(geometry, config, mesh);
  return mesh;
}
}  // namespace

CNEMOGPU::CNEMOGPU(CSolver& solver, CGeometry& geometry, CConfig& c, unsigned short mgLevel)
    : flow(solver), mesh(geometry), config(c), level(mgLevel) {
  c.SetGlobalParam(c.GetKind_Solver(), RUNTIME_FLOW_SYS);
  CheckFlow(c, mesh, flow);
  Gas table{};
#ifdef HAVE_MPP
  MutationStorage storage;
#endif
  try {
    if (auto* native = dynamic_cast<CSU2TCLib*>(flow.GetFluidModel()))
      table = CNEMOGasTableBuilder::Build(*native, c.GetViscous());
#ifdef HAVE_MPP
    else if (auto* mutation = dynamic_cast<CMutationTCLib*>(flow.GetFluidModel()))
      table = CNEMOGasTableBuilder::Build(*mutation, storage, c.GetViscous());
#endif
    else
      SU2_MPI::Error("Unexpected NEMO fluid model.", CURRENT_FUNCTION);
  } catch (const std::exception& error) {
    SU2_MPI::Error(error.what(), CURRENT_FUNCTION);
  }
  if (c.GetMonoatomic()) table.fixedTve = c.GetTemperature_ve_FreeStream();
  const bool implicit = c.GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT;
  // NEMO Euler chooses its GG/LS operator by NUM_METHOD_GRAD; NEMO NS
  // can select an independent reconstruction operator. Within LS the
  // weights always follow NUM_METHOD_GRAD_RECON.
  const auto recon = c.GetKind_Gradient_Method_Recon();
  const auto grad = c.GetViscous() ? recon : c.GetKind_Gradient_Method() == GREEN_GAUSS ? GREEN_GAUSS :
                    recon == WEIGHTED_LEAST_SQUARES ? WEIGHTED_LEAST_SQUARES : LEAST_SQUARES;
  const auto limiter = c.GetKind_SlopeLimit_Flow();
  const double length = limiter == LIMITER::BARTH_JESPERSEN ? 0. : std::abs(c.GetRefElemLength() * c.GetVenkat_LimiterCoeff());
  const auto time = c.GetTime_Marching();
  const bool physical = time == TIME_MARCHING::TIME_STEPPING;
  Options opts{c.GetTime_Domain() ? c.GetDelta_UnstTimeND() : 0., mesh.GetnDim(), c.GetFrozen(), c.GetVTTransferResidualLimiting(),
                     (implicit || c.GetNewtonKrylov()) ? static_cast<unsigned>(c.GetLinear_Solver_Iter()) : 0u,
                     c.GetLinear_Solver_Error(), c.GetMaxUpdateFractionFlow(),
                     physical ? c.GetUnst_CFL() : c.GetCFL(level), c.GetMax_DeltaTime(), c.GetMUSCL_Kappa_Flow(),
                     std::max(length * length * length, std::numeric_limits<double>::epsilon()),
                     level || !c.GetMUSCL_Flow() ? Gradient::First : grad == GREEN_GAUSS ? Gradient::GreenGauss :
                         grad == LEAST_SQUARES ? Gradient::LeastSquares : Gradient::Weighted,
                     limiter == LIMITER::NONE ? Slope::None :
                         limiter == LIMITER::VAN_ALBADA_EDGE ? Slope::VanAlbada : Slope::Venkat,
                     c.GetLimiterIter(), c.GetNEMO_MUSCL_Positivity()};
  opts.unsteadyCfl = c.GetTime_Domain() ? c.GetUnst_CFL() : 0.;
  opts.faceJac = implicit && c.GetNEMO_MUSCL_Pressure_Jacobian();
  if (!level && c.GetMUSCL_Flow())
    std::printf("[CUDA_NEMO] positivity=%s pressure_jacobian=%s\n",
                opts.positivity ? "YES" : "NO", opts.faceJac ? "FACE" : "LEGACY");
  opts.coarse = level != 0;
  opts.residualPerVolume = flow.HasResidualPerVolume();
  if (opts.gradient != Gradient::First && limiter != LIMITER::NONE && limiter != LIMITER::VAN_ALBADA_EDGE) {
    for (unsigned k = 0; k < c.GetnVolumeOutput(); ++k) {
      const auto field = c.GetVolumeOutput_Field(k);
      opts.outputLimiter |= field == "LIMITER" || field.compare(0, 8, "LIMITER_") == 0 ||
                            field == "NEMO_LIMITER" || field.compare(0, 13, "NEMO_LIMITER_") == 0;
    }
  }
  opts.adaptive = c.GetCFL_Adapt();
  if (opts.adaptive) {
    localCfl.resize(mesh.GetnPointDomain());
    opts.global = mesh.GetGlobal_nPointDomain();
    opts.history = level || c.OptionIsSet("OUTLIER_MITIGATION_PARAM") ? 0 : std::min(100ul, c.GetnInner_Iter()-1);
    for (unsigned j = 0; j < 6; ++j) opts.adapt[j] = c.GetCFL_AdaptParam(j);
  }
  opts.regularizeLimiter = c.GetNEMO_Limiter_Regularization();
  opts.limiterCoeff = c.GetVenkat_LimiterCoeff();
  opts.distanceScale = c.GetAdjSharp_LimiterCoeff() * length;
  switch (limiter) {
    case LIMITER::NISHIKAWA_R3: opts.limiter = Slope::R3; break;
    case LIMITER::NISHIKAWA_R4: opts.limiter = Slope::R4; break;
    case LIMITER::NISHIKAWA_R5: opts.limiter = Slope::R5; break;
    case LIMITER::VENKATAKRISHNAN_WANG: opts.limiter = Slope::Wang; break;
    case LIMITER::SHARP_EDGES: opts.limiter = Slope::Sharp; break;
    case LIMITER::WALL_DISTANCE: opts.limiter = Slope::Wall; break;
    case LIMITER::NONE: case LIMITER::VAN_ALBADA_EDGE: case LIMITER::BARTH_JESPERSEN:
    case LIMITER::VENKATAKRISHNAN: break;
    default: SU2_MPI::Error("Unsupported NEMO MUSCL limiter.", CURRENT_FUNCTION);
  }
  if (opts.limiter == Slope::R3 || opts.limiter == Slope::R4 || opts.limiter == Slope::R5) {
    const int power = opts.limiter == Slope::R3 ? 4 : opts.limiter == Slope::R4 ? 5 : 6;
    opts.eps2 = std::max(std::pow(length, power), std::numeric_limits<double>::epsilon());
  }
  if (const char* strict = std::getenv("SU2_NEMO_STRICT")) {
    if (std::string(strict) != "0" && std::string(strict) != "1")
      SU2_MPI::Error("SU2_NEMO_STRICT must be 0 or 1.", CURRENT_FUNCTION);
    opts.strict = std::string(strict) == "1";
  }
  opts.viscous = c.GetViscous();
  opts.axisymmetric = c.GetAxisymmetric();
  table.fluxElectrons = c.GetIonization() ? 1 : 0;
  opts.heavy = table.ns - table.fluxElectrons;
  if (opts.viscous) {
    transport.resize(mesh.GetnPoint());
    opts.massFractionGradient = c.GetNEMOUseMassFractionGradient();
    opts.viscGradient = c.GetKind_Gradient_Method() == GREEN_GAUSS ? Gradient::GreenGauss : Gradient::Weighted;
    opts.prandtl = c.GetPrandtl_Lam();
    // BC_Smoluchowski_Maxwell calls CNEMOGas::ComputeGasConstant.
    // Its MassFrac is set by SetTDStatePTTv (initial freestream or
    // prescribed inlet), not by nodal SetTDStateRhosTTv recovery.
    opts.slipGasConstant = c.GetGas_Constant();
    for (unsigned m = 0; m < mesh.GetnMarker(); ++m) {
      if (c.GetMarker_All_KindBC(m) != SUPERSONIC_INLET) continue;
      const auto* y = c.GetInlet_MassFrac();
      double mass = 0.;
      for (int s = 0; s < table.ns; ++s) mass += y[s] * table.species[s].mass;
      opts.slipGasConstant = table.ru / mass;
      break;
    }
    opts.superCatalytic = c.GetnWall_Catalytic() && c.GetSupercatalytic_Wall();
    opts.catalyticEfficiency = c.GetCatalytic_Efficiency();
    if (opts.superCatalytic) {
      const auto* y = c.GetSupercatalytic_Wall_Composition();
      if (!y) SU2_MPI::Error("Missing supercatalytic wall composition.", CURRENT_FUNCTION);
      std::copy_n(y, table.ns, opts.wallY);
    }
  }
  opts.flux = Scheme(c);
  opts.mach = c.GetMach();
  opts.mswAlpha = c.GetMSW_Alpha();
  opts.lax = c.GetKappa_1st_Flow();
  if (opts.flux == Flux::Lax) opts.gradient = Gradient::First;
  opts.dualOrder = time == TIME_MARCHING::DT_STEPPING_1ST ? 1 : time == TIME_MARCHING::DT_STEPPING_2ND ? 2 : 0;
  opts.classical = !c.GetNewtonKrylov() && c.GetKind_TimeIntScheme_Flow() == CLASSICAL_RK4_EXPLICIT;
  if (c.GetNewtonKrylov()) {
    const auto ip = c.GetNewtonKrylovIntParam();
    const auto dp = c.GetNewtonKrylovDblParam();
    opts.newton = {true, implicit, ip[0], ip[1], ip[2], dp[0], dp[1], dp[2], dp[3], dp[4]};
    opts.global = mesh.GetGlobal_nPointDomain();
  }
  if (implicit || c.GetNewtonKrylov()) {
    const auto linear = opts.newton.enabled ? (c.GetNewtonKrylovIntParam()[3] ? FGCRODR : FGMRES)
                                             : c.GetKind_Linear_Solver();
    const auto prec = EffectivePreconditioner(c.GetKind_Linear_Solver_Prec());
    opts.linear = linear == FGCRODR ? Linear::GCRODR : linear == BCGSTAB ? Linear::BiCGSTAB : linear == CONJUGATE_GRADIENT ? Linear::CG :
                  linear == SMOOTHER ? Linear::Smoother : linear == RESTARTED_FGMRES ? Linear::Restarted : Linear::FGMRES;
    if (prec != c.GetKind_Linear_Solver_Prec() && !level && SU2_MPI::GetRank() == MASTER_NODE)
      std::printf("[CUDA_NEMO] Q_* compatibility: quantization=OFF precision=FP64 (same as NEMO CPU)\n");
    opts.prec = prec == IDENTITY ? Prec::Identity : prec == JACOBI ? Prec::Jacobi : prec == ILU ? Prec::ILU : Prec::LUSGS;
    if (prec == LINELET) opts.prec = Prec::Linelet;
    if (prec == ILU) opts.fill = c.GetIluOptions().FillIn;
    if (!implicit) opts.prec = Prec::Identity;
    opts.omega = c.GetLinear_Solver_Smoother_Relaxation();
    const auto inner = c.GetKind_Linear_Solver_Inner();
    if (inner == LINEAR_SOLVER_INNER::SMOOTHER) opts.inner = Inner::Smoother;
    if (inner == LINEAR_SOLVER_INNER::BCGSTAB) {
      // Match CSysSolve::SetupNestedSolver: a nonlinear preconditioner
      // requires a flexible outer solver.
      if (linear != BCGSTAB && linear != CONJUGATE_GRADIENT) opts.inner = Inner::BiCGSTAB;
      else std::printf("[CUDA_NEMO] BCGSTAB inner solver disabled for a non-flexible outer method.\n");
    }
    opts.window = (linear == RESTARTED_FGMRES || linear == FGCRODR)
                      ? std::min<unsigned long>(opts.steps, c.GetLinear_Solver_Restart_Frequency())
                      : linear == FGMRES ? opts.steps : 1u;
    if (linear == FGCRODR)
      opts.deflation = std::min<unsigned long>(opts.window - 1, c.GetLinear_Solver_Restart_Deflation());
  }
  opts.periodic = c.GetnMarker_Periodic() > 0;
  if (opts.cfl > 0) localDt.resize(mesh.GetnPoint());
  try {
    auto& farfield = *static_cast<CNEMOEulerSolver&>(flow).node_infty;
    // Preserve a restart seed, or the specified Tv branch of a new thermal-table case.
    const auto* restartPrim = (c.GetRestart() || table.thermal.enabled) ? flow.GetNodes()->GetPrimitive(0) : nullptr;
    std::vector<double> restart;
    if (restartPrim && opts.viscous) {
      const auto np = flow.GetnPrimVar() - 2;
      restart.resize(mesh.GetnPoint() * np);
      for (size_t i = 0; i < mesh.GetnPoint(); ++i)
        std::copy_n(flow.GetNodes()->GetPrimitive(i), np, restart.data() + i * np);
      restartPrim = restart.data();
    }
    auto packed = Pack(mesh, c, farfield, monitors);
    if (implicit) PackPreconditioner(mesh, c, opts, packed);
    packed.multigrid = !c.GetNewtonKrylov() && c.GetnMGLevels() != 0;
    packed.smoothing = level < c.GetnMGLevels() && c.GetMGOptions().MG_CorrecSmooth[level] > 0;
    if (level) {
      packed.childOffsets.push_back(0);
      for (size_t i = 0; i < packed.owned; ++i) {
        for (unsigned j = 0; j < mesh.nodes->GetnChildren_CV(i); ++j) {
          auto child = mesh.nodes->GetChildren_CV(i,j);
          if (child > INT_MAX) throw std::overflow_error("NEMO multigrid child index overflow.");
          packed.children.push_back(static_cast<unsigned>(child));
        }
        packed.childOffsets.push_back(packed.children.size());
      }
    }
    loads.resize(packed.ranges.size());
    if (opts.dualOrder) {
      packed.timeN = flow.GetNodes()->GetSolution_time_n(0);
      if (opts.dualOrder == 2) packed.timeNm1 = flow.GetNodes()->GetSolution_time_n1(0);
    }
    if (!c.GetNewtonKrylov() && c.GetKind_TimeIntScheme_Flow() == RUNGE_KUTTA_EXPLICIT)
      for (unsigned i = 0; i < c.GetnRKStep(); ++i) packed.rk.push_back(c.Get_Alpha_RKStep(i));
    device = CreateDevice(table, packed, flow.GetNodes()->GetSolution().data(), restartPrim, opts);
  } catch (const std::exception& err) {
    SU2_MPI::Error(err.what(), CURRENT_FUNCTION);
  }
  flow.Min_Delta_Time = flow.Max_Delta_Time = opts.dt;
  const double cfl = physical ? c.GetUnst_CFL() : opts.cfl;
  // With a fixed physical step SU2 sets nodal CFL to zero but retains
  // the configured CFL for the history statistics.
  flow.SetCFL_Local_Stats(physical && cfl == 0. ? c.GetCFL(MESH_0) : cfl);
  for (size_t i = 0; i < mesh.GetnPoint(); ++i) {
    flow.GetNodes()->SetDelta_Time(i, opts.dt);
    flow.GetNodes()->SetLocalCFL(i, cfl);
  }
}

CNEMOGPU::~CNEMOGPU() = default;

void CNEMOGPU::BuildHierarchy(CSolver*** solver, CGeometry** geometry) {
  const char* legacy = std::getenv("SU2_NEMO_MG_LEGACY_WALL");
  std::printf("[CUDA_NEMO] FAS levels=%u wall_projection=%s\n", config.GetnMGLevels()+1,
              legacy && std::string(legacy) == "1" ? "LEGACY" : "MOMENTUM");
  for (unsigned short l = 1; l <= config.GetnMGLevels(); ++l) {
    coarse.emplace_back(std::make_unique<CNEMOGPU>(*solver[l][FLOW_SOL], *geometry[l], config, l));
    for (size_t i = 0; i < geometry[l]->GetnPointDomain(); ++i) {
      const auto* nodes = geometry[l]->nodes;
      for (unsigned j = 0; j < nodes->GetnChildren_CV(i); ++j)
        if (nodes->GetChildren_CV(i,j) >= geometry[l-1]->GetnPoint())
          SU2_MPI::Error("Invalid NEMO multigrid parent-child map.", CURRENT_FUNCTION);
    }
  }
}

void CNEMOGPU::Restrict(unsigned short fine) {
  Level(fine).device->Restrict(*Level(fine+1).device, config.GetDamp_Res_Restric(), config.GetInnerIter(),
                               config.GetMUSCLRampValue(), config.GetDelta_UnstTimeND());
}

double CNEMOGPU::Correct(unsigned short fine) {
  const auto& mg = config.GetMGOptions();
  const auto sum = Level(fine).device->Prolong(*Level(fine+1).device, config.GetDamp_Correc_Prolong(), mg.MG_CorrecSmooth[fine],
                              mg.MG_Smooth_Coeff, false, mg.MG_Smooth_Output);
  return std::sqrt(sum / (flow.GetnVar()*double(Level(fine).mesh.GetGlobal_nPointDomain())));
}

void CNEMOGPU::Promote(unsigned short from) {
  Level(from-1).device->Prolong(*Level(from).device, 1., 0, 0., true, false);
}

void CNEMOGPU::FinishCycle(unsigned short active, bool ramp) {
  snapshotReady = false;
  auto& top = Level(active);
  top.snapshotReady = false;
  startupCfl = 0.;
  const bool adapt = !active && !ramp && !localCfl.empty();
  for (auto& grid : coarse) grid->startupCfl = 0.;
  // Native FAS refreshes primitives on mesh zero only. During startup the
  // active coarse level reports the last smoother's input, before its update.
  if (active) {
    // No updates on the fine grid during coarse-grid startup.
    config.SetNonphysical_Points(0);
    return;
  }
  if (adapt) {
    double scale = 1.;
    for (auto& grid : coarse) {
      const double base = config.GetCFL(grid->level);
      scale *= base / config.GetCFL(grid->level - 1);
      grid->device->AdaptCoarseCfl(config.GetInnerIter(), base, scale);
    }
  }
  // The fine-level stats read also completes the preceding coarse updates.
  auto r = device->FinishCycle(config.GetInnerIter(), adapt);
  if (config.GetComm_Level() == COMM_FULL) {
    unsigned long local = r.restored, recovered = local;
    if (SU2_MPI::GetSize() > 1)
      SU2_MPI::Allreduce(&local, &recovered, 1, MPI_UNSIGNED_LONG, MPI_SUM, SU2_MPI::GetComm());
    config.SetNonphysical_Points(recovered);
  }
  if (adapt) {
#ifdef HAVE_MPI
    if (SU2_MPI::GetSize() > 1) {
      MPI_Allreduce(MPI_IN_PLACE, &r.minCfl, 1, MPI_DOUBLE, MPI_MIN, SU2_MPI::GetComm());
      MPI_Allreduce(MPI_IN_PLACE, &r.maxCfl, 1, MPI_DOUBLE, MPI_MAX, SU2_MPI::GetComm());
      MPI_Allreduce(MPI_IN_PLACE, &r.sumCfl, 1, MPI_DOUBLE, MPI_SUM, SU2_MPI::GetComm());
    }
#endif
    flow.Min_CFL_Local = r.minCfl;
    flow.Max_CFL_Local = r.maxCfl;
    flow.Avg_CFL_Local = r.sumCfl / mesh.GetGlobal_nPointDomain();
  }
}

// Freeze every level before the first sweep. In a FAS cycle the first
// restriction overwrites coarse U *before* the first coarse smoothing step.
// At startup (also after a restart) the constructor has copied both histories.
void CNEMOGPU::BeginPhysicalStep() {
  const auto current = config.GetTimeIter();
  if (previousTime == current) return;
  if (previousTime != ~0ul) {
    try {
      device->ShiftPhysicalTime();
      for (auto& other : coarse) other->device->ShiftPhysicalTime();
    } catch (const std::exception& err) {
      SU2_MPI::Error(err.what(), CURRENT_FUNCTION);
    }
  }
  previousTime = current;
}

void CNEMOGPU::Step(int rk) {
  snapshotReady = false;
  try {
    auto r = device->Step(config.GetInnerIter(), config.GetMUSCLRampValue(),
                          config.GetTimeIter() == config.GetRestart_Iter(), rk,
                          startupCfl > 0. ? startupCfl : config.GetCFL(level), startupCfl > 0.);
    if (!level && r.physicalDt > 0.) config.SetDelta_UnstTimeND(r.physicalDt);
#ifdef HAVE_MPI
    if (SU2_MPI::GetSize() > 1) {
      const auto comm = SU2_MPI::GetComm();
      if (!localDt.empty()) {
        MPI_Allreduce(MPI_IN_PLACE, &r.minDt, 1, MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(MPI_IN_PLACE, &r.maxDt, 1, MPI_DOUBLE, MPI_MAX, comm);
      }
      if (!localCfl.empty() && rk < 0) {
        MPI_Allreduce(MPI_IN_PLACE, &r.minCfl, 1, MPI_DOUBLE, MPI_MIN, comm);
        MPI_Allreduce(MPI_IN_PLACE, &r.maxCfl, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, &r.sumCfl, 1, MPI_DOUBLE, MPI_SUM, comm);
      }
      unsigned long long counters[] = {r.relaxed, r.clipped, r.restored, r.equilibrated, r.fallback,
                                       r.reconstructed, r.limited, r.invalidSpecies};
      MPI_Allreduce(MPI_IN_PLACE, counters, 8, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
      r.relaxed = counters[0];
      r.clipped = counters[1];
      r.restored = counters[2];
      r.equilibrated = counters[3];
      r.fallback = counters[4];
      r.reconstructed = counters[5];
      r.limited = counters[6];
      r.invalidSpecies = counters[7];
    }
#endif
    if (!localDt.empty()) {
      flow.Min_Delta_Time = r.minDt;
      flow.Max_Delta_Time = r.maxDt;
    }
    if (!localCfl.empty() && rk < 0) {
      flow.Min_CFL_Local = r.minCfl;
      flow.Max_CFL_Local = r.maxCfl;
      flow.Avg_CFL_Local = r.sumCfl / mesh.GetGlobal_nPointDomain();
    }
    config.SetNonphysical_Points(r.restored);
    if (r.restored || r.equilibrated)
      std::printf("[CUDA_NEMO_RECOVERY] restored=%u equilibrated=%u\n", r.restored, r.equilibrated);
    if (config.GetMUSCL_Flow()) config.SetNonphysical_Reconstr(r.fallback);
    if (std::getenv("SU2_NEMO_LINEAR_REPORT") && (!localDt.empty() || config.GetMUSCL_Flow()))
      std::printf("[CUDA_NEMO_SPACE] min_dt=%.17e max_dt=%.17e reconstructed=%llu fallback=%llu\n",
                  r.minDt, r.maxDt, r.reconstructed, r.fallback);
    if (config.GetNEMO_MUSCL_Positivity() && std::getenv("SU2_NEMO_LINEAR_REPORT"))
      std::printf("[NEMO_POSITIVITY] limited=%llu invalid=%llu fallback=%llu\n",
                  r.limited, r.invalidSpecies, r.fallback);
    if (config.GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT || config.GetNewtonKrylov()) {
      flow.SetIterLinSolver(r.iterations);
      flow.SetResLinSolver(r.estimated);
      if (std::getenv("SU2_NEMO_LINEAR_REPORT"))
        std::printf("[CUDA_NEMO_LINEAR] it=%u estimate=%.17e true=%.17e relaxed=%u clipped=%u\n",
                    r.iterations, r.estimated, r.checked, r.relaxed, r.clipped);
    }
    flow.ResidualReductions_FromAllThreads(&mesh, &config, r.squares, r.maximum, r.index, r.volumeSquares);
  } catch (const std::exception& err) {
    SU2_MPI::Error(err.what(), CURRENT_FUNCTION);
  }
}

void CNEMOGPU::PrepareOutput() {
  if (snapshotReady) return;
  if (std::getenv("SU2_NEMO_OUTPUT_REPORT"))
    std::printf("[CUDA_NEMO_SNAPSHOT] time=%lu inner=%lu\n", config.GetTimeIter(), config.GetInnerIter());
  auto* nodes = static_cast<CNEMOEulerVariable*>(flow.GetNodes());
  try {
    device->Download(nodes->GetSolution().data(), nodes->GetPrimitive(0), &flow.LinSysRes[0], localDt.data(), localCfl.data(),
                     transport.data(), transport.empty() ? nullptr : nodes->GetGradient_Primitive().data(),
                     !transport.empty() && config.GetnWall_Catalytic() ? nodes->GetEve(0) : nullptr,
                     nodes->GetLimiter_Primitive().data());
  } catch (const std::exception& err) {
    SU2_MPI::Error(err.what(), CURRENT_FUNCTION);
  }
  for (size_t i = 0; i < mesh.GetnPoint(); ++i) {
    if (!transport.empty()) {
      const auto& z = transport[i];
      static_cast<CNEMONSVariable*>(nodes)->SetTransport(i, z.mu, z.ktr, z.kve, z.diff);
    }
    nodes->SetVelocity2(i);
    if (!localDt.empty()) nodes->SetDelta_Time(i, localDt[i]);
    if (i < localCfl.size()) nodes->SetLocalCFL(i, localCfl[i]);
  }
  if (!transport.empty() && config.GetnWall_Catalytic()) {
    auto* gas = static_cast<CNEMOEulerSolver&>(flow).GetFluidModel();
    const auto ns = config.GetnSpecies();
    std::vector<su2double> partial(config.GetNEMOLocalMPPWallEnthalpy() ? ns : 0);
    for (unsigned m = 0; m < mesh.GetnMarker(); ++m) {
      if (!config.GetCatalytic_Wall(m)) continue;
      for (size_t j = 0; j < mesh.nVertex[m]; ++j) {
        const auto i = mesh.vertex[m][j]->GetNode();
        const auto* v = nodes->GetPrimitive(i);
        // Mutation++ gets enthalpies from its active mixture, ignoring the
        // temperature arguments. Refresh it only for vertices being written.
        if (!partial.empty()) {
          std::copy_n(v, ns, partial.begin());
          gas->SetTDStateRhosTTv(partial, v[ns], v[ns + 1]);
        }
        const auto& h = gas->ComputeSpeciesEnthalpy(v[ns], v[ns + 1], nodes->GetEve(i));
        std::copy_n(h.data(), ns, nodes->GetEnthalpys(i));
      }
    }
  }
  // Populate per-vertex Cp, wall shear, Y+ and heat for SU2 writers.
  // Scalar histories were already evaluated on the updated device state.
  flow.Pressure_Forces(&mesh, &config);
  flow.Momentum_Forces(&mesh, &config);
  if (!transport.empty()) flow.Friction_Forces(&mesh, &config);
  if (!level) flow.ComputeVertexTractions(&mesh, &config);
  snapshotReady = true;
}

// Only the three integrals per marker and the heat diagnostics cross PCIe.
// Keep SU2's reference conventions, combined objectives and MPI reductions.
void CNEMOGPU::Monitor() {
  if (!level && config.GetFinestMesh()) return Level(config.GetFinestMesh()).Monitor();
  if (config.GetInvDesign_Cp() || config.GetInvDesign_HeatFlux() ||
      !config.GetCustomOutputs().empty() || config.GetnMarker_PyCustom())
    PrepareOutput();
  if (config.GetnMarker_Analyze()) {
    auto& sums = static_cast<CNEMOEulerSolver&>(flow).surfaceIntegrals;
    sums.resize(config.GetnMarker_Analyze());
    try {
      device->Analyze(config.GetGas_ConstantND(), config.GetGamma(), config.GetKind_Average() == AVERAGE_MASSFLUX,
                      sums.data());
    } catch (const std::exception& err) {
      SU2_MPI::Error(err.what(), CURRENT_FUNCTION);
    }
    if (std::getenv("SU2_NEMO_OUTPUT_REPORT"))
      std::printf("[CUDA_NEMO_ANALYZE] level=%u markers=%zu bytes=%zu\n", unsigned(level), sums.size(),
                  sums.size() * sizeof(SurfaceIntegral));
  }
  if (!config.GetnMarker_Monitoring()) return;
  using Base = CFVMFlowSolverBase<CNEMOEulerVariable, ENUM_REGIME::COMPRESSIBLE>;
  auto& s = static_cast<Base&>(flow);
  try {
    device->Monitor(s.Pressure_Inf, 1. / s.AeroCoeffForceRef, config.GetRefLength(), loads.data());
  } catch (const std::exception& err) {
    SU2_MPI::Error(err.what(), CURRENT_FUNCTION);
  }

  const double alpha = config.GetAoA() * PI_NUMBER / 180., beta = config.GetAoS() * PI_NUMBER / 180.;
  const unsigned count = config.GetnMarker_Monitoring();
  auto publish = [&](unsigned part, auto& markers, auto& total, auto& surfaces) {
    markers.setZero();
    total.setZero();
    surfaces.setZero();
    for (unsigned m = 0; m < loads.size(); ++m) {
      const int monitor = monitors[m];
      if (monitor < 0) continue;
      const auto* a = loads[m].data + part * Load::stride;
      auto coeff = ComputeAeroCoeffsFromForceMoment<Base::AeroCoeffs>(
          mesh.GetnDim(), cos(alpha), sin(alpha), cos(beta), sin(beta), a, a + 3, a + 6, a + 9, a + 12);
      AddCoeffContribution(m, monitor, coeff, markers, total, surfaces);
      markers.CEff[m] = markers.CL[m] / (markers.CD[m] + EPS);
      markers.CMerit[m] = markers.CT[m] / (markers.CQ[m] + EPS);
    }
    for (unsigned i = 0; i < count; ++i)
      surfaces.CEff[i] = surfaces.CL[i] / (surfaces.CD[i] + EPS);
    total.CEff = total.CL / (total.CD + EPS);
    total.CMerit = total.CT / (total.CQ + EPS);
    ReduceCoeffsMPI(&config, total, surfaces);
    AccumulateTotalCoeffs(&config, total, surfaces, s.TotalCoeff, s.SurfaceCoeff, part == 0);
  };
  publish(0, s.InvCoeff, s.AllBoundInvCoeff, s.SurfaceInvCoeff);
  publish(1, s.MntCoeff, s.AllBoundMntCoeff, s.SurfaceMntCoeff);
  if (!config.GetViscous()) return;
  publish(2, s.ViscCoeff, s.AllBoundViscCoeff, s.SurfaceViscCoeff);
  std::fill(s.Surface_HF_Visc.begin(), s.Surface_HF_Visc.end(), 0.);
  std::fill(s.Surface_MaxHF_Visc.begin(), s.Surface_MaxHF_Visc.end(), 0.);
  s.AllBound_HF_Visc = s.AllBound_MaxHF_Visc = 0.;
  for (unsigned m = 0; m < loads.size(); ++m) {
    const int monitor = monitors[m];
    if (monitor < 0 || !config.GetViscous_Wall(m)) continue;
    const auto* a = loads[m].data + Load::heat;
    s.HF_Visc[m] = a[0];
    s.MaxHF_Visc[m] = std::pow(a[1], 1. / 8.);
    s.AllBound_HF_Visc += a[0];
    s.AllBound_MaxHF_Visc += a[1];
    s.Surface_HF_Visc[monitor] += a[0];
    s.Surface_MaxHF_Visc[monitor] += a[1];
  }
  if (config.GetComm_Level() == COMM_FULL) {
    s.AllBound_HF_Visc = MPIReduceSum(s.AllBound_HF_Visc);
    s.AllBound_MaxHF_Visc = MPIReduceSum(s.AllBound_MaxHF_Visc);
    MPIReduceSumInPlace(s.Surface_HF_Visc.data(), count);
    MPIReduceSumInPlace(s.Surface_MaxHF_Visc.data(), count);
  }
  for (auto& q : s.Surface_MaxHF_Visc) q = std::pow(q, 1. / 8.);
  s.Total_Heat = s.AllBound_HF_Visc;
  s.Total_MaxHeat = s.AllBound_MaxHF_Visc = std::pow(s.AllBound_MaxHF_Visc, 1. / 8.);
}
