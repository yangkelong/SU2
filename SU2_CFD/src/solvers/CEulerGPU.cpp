/*!
 * \file CEulerGPU.cpp
 * \brief Pack the SU2 mesh once and publish only reduced Euler diagnostics between output events.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "../../include/solvers/CEulerGPU.hpp"
#include "../drivers/device_mesh.hpp"
#include "../../include/solvers/CNSSolver.hpp"
#include "../../include/solvers/CTurbSolver.hpp"
#include "../../include/solvers/CIncEulerSolver.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>

#ifdef HAVE_MPI
#include "su2_mpi_mesh.hpp"
#endif

namespace {
su2gpu::Gradient gradientMethod(unsigned short method) {
  switch (method) {
    case GREEN_GAUSS: return su2gpu::Gradient::GreenGauss;
    case LEAST_SQUARES: return su2gpu::Gradient::LeastSquares;
    case WEIGHTED_LEAST_SQUARES: return su2gpu::Gradient::Weighted;
    default: SU2_MPI::Error("CUDA_FLOW requires Green-Gauss or least-squares gradients.", CURRENT_FUNCTION);
  }
  return su2gpu::Gradient::GreenGauss;
}

using su2gpu::FluxScheme;
using su2gpu::Limiter;
using su2gpu::LuSgs;

/// Common spelling for option parsing and the reported active preconditioner.
const char* luSgsName(LuSgs method) {
  switch (method) {
    case LuSgs::Multicolor: return "MULTICOLOR";
    case LuSgs::Level: return "LEVEL";
    case LuSgs::Line: return "LINE";
    case LuSgs::Jacobi: return "JACOBI";
    case LuSgs::Ras: return "RAS";
    default: return "NONE";
  }
}

/// Validate tuning values before allocating any schedule or capturing the CUDA graph.
unsigned luSgsParameter(const char* name, bool applicable, unsigned fallback, unsigned minimum, unsigned maximum) {
  const char* value = std::getenv(name);
  if (!value) return fallback;
  char* end = nullptr;
  const long n = std::strtol(value, &end, 10);
  if (!applicable || *end || n < minimum || n > maximum)
    SU2_MPI::Error(std::string("Incompatible or invalid ") + name + " (range " + std::to_string(minimum) + " to " +
                       std::to_string(maximum) + " for the selected LU-SGS method).", CURRENT_FUNCTION);
  return static_cast<unsigned>(n);
}

using su2gpu::RoeDissipation;

RoeDissipation roeDissipation(const CConfig* c) {
  switch (c->GetKind_RoeLowDiss()) {
    case NO_ROELOWDISS: return RoeDissipation::Standard;
    case FD: return RoeDissipation::FD;
    case NTS: return RoeDissipation::NTS;
    case FD_DUCROS: return RoeDissipation::FDDucros;
    case NTS_DUCROS: return RoeDissipation::NTSDucros;
  }
  SU2_MPI::Error("Unknown CUDA_FLOW ROE_LOW_DISSIPATION option.", CURRENT_FUNCTION);
  return RoeDissipation::Standard;
}

Limiter makeLimiter(LIMITER type, double length) {
  using Kind = Limiter::Kind;
  const double eps = std::numeric_limits<double>::epsilon();
  const double eps3 = std::max(length * length * length, eps);
  switch (type) {
    case LIMITER::NONE: return {Kind::None, 0.0};
    case LIMITER::VAN_ALBADA_EDGE: return {Kind::VanAlbada, 0.0};
    case LIMITER::VENKATAKRISHNAN: return {Kind::Venkat, eps3};
    case LIMITER::VENKATAKRISHNAN_WANG: return {Kind::Wang, eps};
    case LIMITER::BARTH_JESPERSEN: return {Kind::Barth, eps};
    case LIMITER::NISHIKAWA_R3: return {Kind::R3, std::max(std::pow(length, 4), eps)};
    case LIMITER::NISHIKAWA_R4: return {Kind::R4, std::max(std::pow(length, 5), eps)};
    case LIMITER::NISHIKAWA_R5: return {Kind::R5, std::max(std::pow(length, 6), eps)};
    case LIMITER::SHARP_EDGES: return {Kind::Sharp, eps3};
    case LIMITER::WALL_DISTANCE: return {Kind::Wall, eps3};
  }
  SU2_MPI::Error("Unknown CUDA_FLOW MUSCL limiter.", CURRENT_FUNCTION);
  return {};
}

FluxScheme fluxScheme(const CConfig* c) {
  if (c->GetKind_ConvNumScheme_Flow() == SPACE_CENTERED) {
    if (c->GetKind_Centered_Flow() == CENTERED::JST) return FluxScheme::Jst;
    if (c->GetKind_Centered_Flow() == CENTERED::JST_KE) return FluxScheme::JstKe;
  } else if (c->GetKind_ConvNumScheme_Flow() == SPACE_UPWIND) {
    switch (c->GetKind_Upwind_Flow()) {
      case UPWIND::ROE: return FluxScheme::Roe;
      case UPWIND::AUSM: return FluxScheme::Ausm;
      case UPWIND::AUSMPLUSUP: return FluxScheme::AusmUp;
      case UPWIND::HLLC: return FluxScheme::Hllc;
      case UPWIND::SW: return FluxScheme::Sw;
      case UPWIND::MSW: return FluxScheme::Msw;
      default: break;
    }
  }
  SU2_MPI::Error("CUDA_FLOW supports ROE, AUSM, AUSMPLUSUP, HLLC, SW, MSW, JST and JST_KE.", CURRENT_FUNCTION);
  return FluxScheme::Roe;
}

void CheckOptions(const CConfig* c) {
  for (unsigned f = 0; f < c->GetnVolumeOutputFiles(); ++f)
    if (!c->GetVolumeOutputFrequency(f))
      SU2_MPI::Error("CUDA_FLOW requires positive OUTPUT_WRT_FREQ values.", CURRENT_FUNCTION);
  const auto scheme = c->GetKind_TimeIntScheme_Flow();
  if (scheme != EULER_EXPLICIT && scheme != EULER_IMPLICIT)
    SU2_MPI::Error("CUDA_FLOW requires TIME_DISCRE_FLOW= EULER_EXPLICIT or EULER_IMPLICIT.", CURRENT_FUNCTION);
  if (scheme == EULER_IMPLICIT) {
    const auto solver = c->GetKind_Linear_Solver();
    const auto prec = c->GetKind_Linear_Solver_Prec();
    const auto steps = c->GetLinear_Solver_Iter();
    const auto window = solver == RESTARTED_FGMRES ? std::min(steps, c->GetLinear_Solver_Restart_Frequency()) : steps;
    if ((solver != FGMRES && solver != RESTARTED_FGMRES) ||
        (prec != JACOBI && prec != ILU && prec != LU_SGS) ||
        c->GetKind_Linear_Solver_Inner() != LINEAR_SOLVER_INNER::NONE)
      SU2_MPI::Error("Implicit CUDA_FLOW requires FGMRES or RESTARTED_FGMRES, JACOBI, ILU(0) or LU-SGS, "
                     "no inner solver.", CURRENT_FUNCTION);
    if (!window || window > 1000 || steps > USHRT_MAX)
      SU2_MPI::Error("CUDA_FLOW needs 1-65535 linear iterations and a Krylov subspace of 1-1000 vectors.",
                     CURRENT_FUNCTION);
    if (prec == ILU && c->GetIluOptions().FillIn)
      SU2_MPI::Error("CUDA_FLOW requires LINEAR_SOLVER_ILU_FILL_IN=0.", CURRENT_FUNCTION);
  }
  const auto kind = c->GetKind_Solver();
  const bool inc = kind == MAIN_SOLVER::INC_EULER;
  const bool turb = kind == MAIN_SOLVER::RANS;
  const bool visc = turb || kind == MAIN_SOLVER::NAVIER_STOKES;
  const auto flux = inc ? FluxScheme::Roe : fluxScheme(c);
  const bool centered = flux == FluxScheme::Jst || flux == FluxScheme::JstKe;
  if (flux == FluxScheme::AusmUp && scheme == EULER_IMPLICIT && c->GetUse_Accurate_Jacobians())
    SU2_MPI::Error("CUDA_FLOW AUSMPLUSUP requires the default approximate Jacobian.", CURRENT_FUNCTION);
  if (flux != FluxScheme::Roe && c->GetKind_Species_Model() != SPECIES_MODEL::NONE)
    SU2_MPI::Error("CUDA_FLOW species requires ROE.", CURRENT_FUNCTION);
  const bool periodic = c->GetnMarker_Periodic() != 0;
  const bool periodicSolver = kind == MAIN_SOLVER::EULER || kind == MAIN_SOLVER::NAVIER_STOKES ||
                              kind == MAIN_SOLVER::RANS;
  if (periodic && ((c->GetnMarker_Periodic() % 2) || !periodicSolver ||
                   c->GetKind_Species_Model() != SPECIES_MODEL::NONE ||
                   (turb && c->GetTime_Marching() == TIME_MARCHING::TIME_STEPPING) ||
                   c->GetKind_Streamwise_Periodic() != ENUM_STREAMWISE_PERIODIC::NONE))
    SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC supports matched pairs with compressible EULER, "
                   "NAVIER_STOKES or RANS and ROE, AUSM, AUSMPLUSUP, HLLC, SW, MSW, JST or JST_KE.",
                   CURRENT_FUNCTION);
  if ((inc || c->GetKind_Species_Model() != SPECIES_MODEL::NONE) && scheme != EULER_EXPLICIT)
    SU2_MPI::Error("CUDA_FLOW requires explicit Euler for INC_EULER and species.", CURRENT_FUNCTION);
  if ((inc && (c->GetKind_ConvNumScheme_Flow() != SPACE_UPWIND || c->GetKind_Upwind_Flow() != UPWIND::FDS)) ||
      c->GetMUSCLRamp())
    SU2_MPI::Error("CUDA_FLOW requires FDS for INC_EULER and no MUSCL ramp.", CURRENT_FUNCTION);
  if (c->Low_Mach_Preconditioning() && (inc || scheme != EULER_IMPLICIT))
    SU2_MPI::Error("CUDA_FLOW LOW_MACH_PREC requires compressible EULER_IMPLICIT.", CURRENT_FUNCTION);
  if (c->Low_Mach_Correction() && (inc || centered || !c->GetMUSCL_Flow()))
    SU2_MPI::Error("CUDA_FLOW LOW_MACH_CORR requires compressible upwind MUSCL_FLOW=YES.", CURRENT_FUNCTION);
  if (c->GetKind_RoeLowDiss() != NO_ROELOWDISS && (!visc || flux != FluxScheme::Roe))
    SU2_MPI::Error("CUDA_FLOW ROE_LOW_DISSIPATION requires NAVIER_STOKES or RANS with ROE.", CURRENT_FUNCTION);
  if (c->GetMUSCL_Flow() && (inc || centered))
    SU2_MPI::Error("CUDA_FLOW MUSCL requires compressible upwind flow.", CURRENT_FUNCTION);
  if (inc) {
    if (c->GetKind_DensityModel() != INC_DENSITYMODEL::CONSTANT || c->GetEnergy_Equation() ||
        c->GetKind_Incomp_System() != INCOMP_SYSTEM::DENSITY_BASED)
      SU2_MPI::Error("CUDA_FLOW INC_EULER requires constant density, artificial compressibility and no energy.", CURRENT_FUNCTION);
  } else if (c->GetKind_FluidModel() != STANDARD_AIR && c->GetKind_FluidModel() != IDEAL_GAS)
    SU2_MPI::Error("CUDA_FLOW requires STANDARD_AIR or IDEAL_GAS.", CURRENT_FUNCTION);
  if (visc && (c->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES || c->GetSBSParam().StochasticBackscatter ||
               c->GetWall_Functions() ||
               (c->GetKind_Gradient_Method() != GREEN_GAUSS && c->GetKind_Gradient_Method() != WEIGHTED_LEAST_SQUARES) ||
               (c->GetKind_ViscosityModel() != VISCOSITYMODEL::CONSTANT &&
                c->GetKind_ViscosityModel() != VISCOSITYMODEL::SUTHERLAND) ||
               c->GetKind_ConductivityModel() != CONDUCTIVITYMODEL::CONSTANT_PRANDTL))
    SU2_MPI::Error("Viscous CUDA_FLOW needs GREEN_GAUSS or WEIGHTED_LEAST_SQUARES, CONSTANT_VISCOSITY or SUTHERLAND and CONSTANT_PRANDTL.", CURRENT_FUNCTION);
  if (turb) {
    if (c->GetKind_TimeIntScheme_Turb() != scheme || c->GetKind_Upwind_Turb() != UPWIND::SCALAR_UPWIND)
      SU2_MPI::Error("CUDA_FLOW RANS requires SCALAR_UPWIND and matching flow/turbulence time schemes.", CURRENT_FUNCTION);
    if (c->GetKind_Turb_Model() == TURB_MODEL::SA) {
      const auto opt = c->GetSAParsedOptions();
      if (opt.version != SA_OPTIONS::NONE || opt.ft2 || opt.qcr2000 || opt.comp || opt.rot || opt.bc)
        SU2_MPI::Error("CUDA_FLOW requires SA_OPTIONS= NONE.", CURRENT_FUNCTION);
    } else {
      const auto opt = c->GetSSTParsedOptions();
      if (c->GetKind_Turb_Model() != TURB_MODEL::SST || !opt.modified || opt.production != SST_OPTIONS::NONE ||
          opt.sust || opt.dll || opt.compSarkar || opt.compWilcox || opt.uq)
        SU2_MPI::Error("CUDA_FLOW supports SA or SST with V1994m or V2003m only.", CURRENT_FUNCTION);
    }
  }
  if (c->GetKind_Species_Model() != SPECIES_MODEL::NONE &&
      (kind != MAIN_SOLVER::NAVIER_STOKES || c->GetKind_Species_Model() != SPECIES_MODEL::SPECIES_TRANSPORT ||
       c->GetKind_Upwind_Species() != UPWIND::SCALAR_UPWIND || c->GetKind_TimeIntScheme_Species() != EULER_EXPLICIT ||
       c->GetKind_Diffusivity_Model() != DIFFUSIVITYMODEL::CONSTANT_DIFFUSIVITY || c->GetSpecies_Clipping() ||
       c->GetCanteraCombustion() || !c->GetnSpecies() || c->GetnSpecies() > 8))
    SU2_MPI::Error("CUDA_FLOW supports 1-8 passive mass fractions with explicit laminar SCALAR_UPWIND, "
                   "constant diffusivity and no clipping.", CURRENT_FUNCTION);
  if (c->GetCFL_Adapt() && (c->GetCFL_AdaptParam(2) <= 0 || c->GetCFL_AdaptParam(0) < 0))
    SU2_MPI::Error("CUDA_FLOW needs a positive CFL minimum and nonnegative decrease factor.", CURRENT_FUNCTION);
  if (c->GetnMGLevels() || c->GetDynamic_Grid() || c->GetDeform_Mesh() ||
      c->GetRampMotionFrame() || c->GetRampOutflow() || c->GetBoolTurbomachinery() || c->GetFixed_CL_Mode() ||
      c->GetNewtonKrylov() || c->GetOutlierMitigationParam()[0] < c->GetnInner_Iter())
    SU2_MPI::Error("CUDA_FLOW requires a fixed grid and incidence, MGLEVEL= 0, no outlier mitigation "
                   "or Newton-Krylov.", CURRENT_FUNCTION);
  if (c->GetAxisymmetric() || c->GetGravityForce() || c->GetBody_Force() || c->GetVorticityConfinement() ||
      c->GetWind_Gust() || c->GetRotating_Frame() || c->GetWeakly_Coupled_Heat() || c->GetHeatSource() ||
      c->GetPyCustomSource() || c->GetVerification_Solution() != VERIFICATION_SOLUTION::NONE ||
      (!turb && c->GetKind_Turb_Model() != TURB_MODEL::NONE) || c->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE ||
      c->GetKind_RadiationModel() != RADIATION_MODEL::NONE)
    SU2_MPI::Error("CUDA_FLOW does not support source terms, verification solutions or coupled models.", CURRENT_FUNCTION);
  if (c->GetEquivArea() || c->GetInvDesign_Cp() || c->GetnMarker_Analyze() || !c->GetCustomOutputs().empty())
    SU2_MPI::Error("CUDA_FLOW cannot provide live fields for inverse design, analysis or custom outputs.", CURRENT_FUNCTION);
}
}  // namespace

CEulerGPU::CEulerGPU(CSolver** solvers, CGeometry* geometry, CConfig* config)
    : flow(*solvers[FLOW_SOL]), geometry(geometry), config(config) {
  using Clock = std::chrono::steady_clock;
  const auto packStart = Clock::now();
  CheckOptions(config);
  config->SetGlobalParam(config->GetKind_Solver(), RUNTIME_FLOW_SYS);
  const unsigned dim = geometry->GetnDim();
  if ((dim != 2 && dim != 3) || !geometry->GetnPointDomain() || geometry->GetGlobal_nPointDomain() >= UINT_MAX ||
      !geometry->GetnPoint() || !geometry->GetnEdge() || geometry->GetnPoint() >= UINT_MAX ||
      geometry->GetnEdge() > INT_MAX)
    SU2_MPI::Error("CUDA_FLOW requires a nonempty 2D/3D mesh with 32-bit indices.", CURRENT_FUNCTION);

  su2gpu::Options o{};
  o.periodic = config->GetnMarker_Periodic() != 0;
  o.periodicPairs = config->GetnMarker_Periodic() / 2;
  o.inc = inc = config->GetKind_Solver() == MAIN_SOLVER::INC_EULER;
  turb = config->GetKind_Solver() == MAIN_SOLVER::RANS;
  o.sa = turb && config->GetKind_Turb_Model() == TURB_MODEL::SA;
  o.sst = turb && !o.sa;
  o.sst2003 = o.sst && config->GetSSTParsedOptions().version == SST_OPTIONS::V2003;
  o.accurateTurb = config->GetUse_Accurate_Turb_Jacobians();
  o.muscl = config->GetMUSCL_Flow();
  o.musclKappa = config->GetMUSCL_Kappa_Flow();
  o.venkatCoeff = config->GetVenkat_LimiterCoeff();
  const double length = fabs(config->GetRefElemLength() * o.venkatCoeff);
  o.distanceScale = config->GetAdjSharp_LimiterCoeff() * length;
  o.flowLimiter = makeLimiter(o.muscl ? config->GetKind_SlopeLimit_Flow() : LIMITER::NONE, length);
  o.limitCutoff = config->GetnInner_Iter() > 0 && config->GetLimiterIter() < config->GetnInner_Iter() - 1;
  o.viscous = viscous = turb || config->GetKind_Solver() == MAIN_SOLVER::NAVIER_STOKES;
  o.nodes = o.stencil = o.points = geometry->GetnPointDomain();
  o.edges = geometry->GetnEdge();
  o.monitors = config->GetnMarker_Monitoring();
  o.steps = config->GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT ? config->GetLinear_Solver_Iter() : 0;
  const bool restarted = config->GetKind_Linear_Solver() == RESTARTED_FGMRES;
  o.window = restarted ? std::min<unsigned long>(o.steps, config->GetLinear_Solver_Restart_Frequency()) : o.steps;
  const auto prec = config->GetKind_Linear_Solver_Prec();
  o.ilu = o.steps && prec == ILU;
  o.luSgs = o.steps && prec == LU_SGS ? LuSgs::Multicolor : LuSgs::None;
  if (const char* requested = std::getenv("SU2_CUDA_LU_SGS")) {
    const std::string mode(requested);
    LuSgs selected = LuSgs::None;
    for (const auto method : {LuSgs::Multicolor, LuSgs::Level, LuSgs::Line, LuSgs::Jacobi, LuSgs::Ras})
      if (mode == luSgsName(method)) selected = method;
    if (selected == LuSgs::None)
      SU2_MPI::Error("SU2_CUDA_LU_SGS must be MULTICOLOR, LEVEL, LINE, JACOBI or RAS.", CURRENT_FUNCTION);
    if (o.luSgs != LuSgs::None) o.luSgs = selected;
  }
  o.luSgsSweeps = luSgsParameter("SU2_CUDA_LU_SGS_SWEEPS", o.luSgs == LuSgs::Jacobi, 3, 1, 64);
  o.rasDomains = luSgsParameter("SU2_CUDA_RAS_DOMAINS", o.luSgs == LuSgs::Ras, 4, 2, 64);
  o.devices = 1;
  if (const char* count = std::getenv("SU2_CUDA_GPUS")) {
    char* end = nullptr;
    const long n = std::strtol(count, &end, 10);
    if (*end || n < 1 || n > 64 || n > o.points)
      SU2_MPI::Error("SU2_CUDA_GPUS must be 1 to 64 and no larger than the mesh.", CURRENT_FUNCTION);
    o.devices = static_cast<unsigned>(n);
  }
  const bool distributed = SU2_MPI::GetSize() > 1;
  if (const char* requested = std::getenv("SU2_CUDA_AMGX")) {
    if (!su2gpu::AmgxAvailable())
      SU2_MPI::Error("SU2_CUDA_AMGX requires an MPI CUDA build with -Dcuda-amgx-root.", CURRENT_FUNCTION);
    if (std::string(requested) == "JACOBI") o.amgx = 1;
    else if (std::string(requested) == "AMG") o.amgx = 2;
    else SU2_MPI::Error("SU2_CUDA_AMGX must be JACOBI or AMG.", CURRENT_FUNCTION);
    if (!o.steps || o.ilu || o.luSgs != su2gpu::LuSgs::None || inc || o.devices != 1 ||
        config->GetKind_Species_Model() != SPECIES_MODEL::NONE)
      SU2_MPI::Error("AmgX requires implicit compressible flow, JACOBI and one GPU per process.", CURRENT_FUNCTION);
  }
  if (const char* profile = std::getenv("SU2_CUDA_AMGX_PROFILE")) {
    if (o.amgx != 2 || (std::string(profile) != "DEFAULT" && std::string(profile) != "COMPACT"))
      SU2_MPI::Error("SU2_CUDA_AMGX_PROFILE accepts DEFAULT or COMPACT and requires SU2_CUDA_AMGX=AMG.",
                     CURRENT_FUNCTION);
    o.compactAmgx = std::string(profile) == "COMPACT";
  }
  o.amgxAggregateSize = o.compactAmgx ? 8 : 2;
  if (const char* selector = std::getenv("SU2_CUDA_AMGX_SELECTOR")) {
    const std::string value(selector);
    if (o.amgx != 2 || (value != "SIZE_2" && value != "SIZE_4" && value != "SIZE_8"))
      SU2_MPI::Error("SU2_CUDA_AMGX_SELECTOR accepts SIZE_2, SIZE_4 or SIZE_8 and requires SU2_CUDA_AMGX=AMG.",
                     CURRENT_FUNCTION);
    o.amgxAggregateSize = value == "SIZE_2" ? 2 : (value == "SIZE_4" ? 4 : 8);
  }
  o.checkLinearResidual = false;
  if (const char* check = std::getenv("SU2_CUDA_TRUE_RESIDUAL")) {
    if (std::string(check) != "0" && std::string(check) != "1")
      SU2_MPI::Error("SU2_CUDA_TRUE_RESIDUAL accepts 0 or 1.", CURRENT_FUNCTION);
    o.checkLinearResidual = o.steps && std::string(check) == "1";
  }
  o.amgxTurb = o.amgx && turb;
  if (const char* requested = std::getenv("SU2_CUDA_AMGX_TURB")) {
    if (std::string(requested) != "NATIVE")
      SU2_MPI::Error("SU2_CUDA_AMGX_TURB must be NATIVE when set.", CURRENT_FUNCTION);
    if (!o.amgx)
      SU2_MPI::Error("SU2_CUDA_AMGX_TURB requires SU2_CUDA_AMGX=JACOBI or AMG.", CURRENT_FUNCTION);
    o.amgxTurb = false;
  }
#ifdef HAVE_MPI
  unsigned backend = o.amgx, turbBackend = o.amgxTurb, luSgs = static_cast<unsigned>(o.luSgs);
  MPI_Bcast(&backend, 1, MPI_UNSIGNED, 0, SU2_MPI::GetComm());
  MPI_Bcast(&turbBackend, 1, MPI_UNSIGNED, 0, SU2_MPI::GetComm());
  MPI_Bcast(&luSgs, 1, MPI_UNSIGNED, 0, SU2_MPI::GetComm());
  if (backend != o.amgx) SU2_MPI::Error("Inconsistent SU2_CUDA_AMGX across ranks.", CURRENT_FUNCTION);
  if (turbBackend != o.amgxTurb) SU2_MPI::Error("Inconsistent SU2_CUDA_AMGX_TURB across ranks.", CURRENT_FUNCTION);
  if (luSgs != static_cast<unsigned>(o.luSgs))
    SU2_MPI::Error("Inconsistent SU2_CUDA_LU_SGS across ranks.", CURRENT_FUNCTION);
  unsigned localOptions[] = {o.luSgsSweeps, o.rasDomains};
  MPI_Bcast(localOptions, 2, MPI_UNSIGNED, 0, SU2_MPI::GetComm());
  if (localOptions[0] != o.luSgsSweeps || localOptions[1] != o.rasDomains)
    SU2_MPI::Error("Inconsistent LU-SGS tuning parameters across MPI ranks.", CURRENT_FUNCTION);
  int compactAmgx = o.compactAmgx;
  MPI_Bcast(&compactAmgx, 1, MPI_INT, 0, SU2_MPI::GetComm());
  if (compactAmgx != o.compactAmgx)
    SU2_MPI::Error("Inconsistent SU2_CUDA_AMGX_PROFILE across ranks.", CURRENT_FUNCTION);
  unsigned aggregateSize = o.amgxAggregateSize;
  MPI_Bcast(&aggregateSize, 1, MPI_UNSIGNED, 0, SU2_MPI::GetComm());
  if (aggregateSize != o.amgxAggregateSize)
    SU2_MPI::Error("Inconsistent SU2_CUDA_AMGX_SELECTOR across ranks.", CURRENT_FUNCTION);
  int checkResidual = o.checkLinearResidual;
  MPI_Bcast(&checkResidual, 1, MPI_INT, 0, SU2_MPI::GetComm());
  if (checkResidual != o.checkLinearResidual)
    SU2_MPI::Error("Inconsistent SU2_CUDA_TRUE_RESIDUAL across ranks.", CURRENT_FUNCTION);
  su2gpu::MpiMesh partition(geometry, distributed || o.amgx);
  if (distributed) {
    if (o.devices > 1) SU2_MPI::Error("Use SU2_CUDA_GPUS=1 per MPI rank.", CURRENT_FUNCTION);
    o.devices = SU2_MPI::GetSize();
  }
#endif
  if (o.devices > 1 && (inc || config->GetKind_Species_Model() != SPECIES_MODEL::NONE))
    SU2_MPI::Error("Multi-GPU CUDA_FLOW requires compressible EULER, NAVIER_STOKES or RANS without species.", CURRENT_FUNCTION);
  if (o.devices > 1) {
    if (const char* mode = std::getenv("SU2_CUDA_PARTITION"))
      if (std::string(mode) != "LINEAR" && std::string(mode) != "GRAPH")
        SU2_MPI::Error("SU2_CUDA_PARTITION must be GRAPH or LINEAR.", CURRENT_FUNCTION);
  }
  const auto marching = config->GetTime_Marching();
  o.physicalStep = marching == TIME_MARCHING::TIME_STEPPING;
  o.dualOrder = marching == TIME_MARCHING::DT_STEPPING_1ST ? 1 : marching == TIME_MARCHING::DT_STEPPING_2ND ? 2 : 0;
  if (o.physicalStep) config->SetDelta_UnstTimeND(config->GetDelta_UnstTime());
  o.physicalDt = config->GetDelta_UnstTimeND();
  if ((o.physicalStep || o.dualOrder) && !(o.physicalDt > 0 && std::isfinite(o.physicalDt)))
    SU2_MPI::Error("CUDA_FLOW needs a finite positive physical time step.", CURRENT_FUNCTION);
  o.gamma = config->GetGamma();
  o.scheme = inc ? FluxScheme::Roe : fluxScheme(config);
  o.mach = config->GetMach();
  o.lowMachCorrection = config->Low_Mach_Correction();
  o.lowMachPreconditioner = config->Low_Mach_Preconditioning();
  o.betaMax = config->GetmaxTurkelBeta();
  o.dissipation = roeDissipation(config);
  if (o.dissipation != RoeDissipation::Standard) {
    for (unsigned f = 0; f < config->GetnVolumeOutput(); ++f)
      o.outputDissipation |= config->GetVolumeOutput_Field(f) == "ROE_DISSIPATION";
    if (o.outputDissipation) dissipation.resize(o.points);
  }
  o.desConstant = config->GetConst_DES();
  if (o.dissipation == RoeDissipation::NTS || o.dissipation == RoeDissipation::NTSDucros) {
    if (!(config->GetRefLength() > 0 && o.desConstant > 0))
      SU2_MPI::Error("CUDA_FLOW NTS requires positive reference length and DES constant.", CURRENT_FUNCTION);
    o.invTimeScale = config->GetModVel_FreeStream() / config->GetRefLength();
  }
  o.mswAlpha = config->GetMSW_Alpha();
  o.jst2 = config->GetKappa_2nd_Flow();
  o.jst4 = config->GetKappa_4th_Flow();
  o.jstFix = config->GetCent_Jac_Fix_Factor();
  o.jstStretch = 0.3;
  o.kappa = config->GetRoe_Kappa();
  o.entropy = config->GetEntropyFix_Coeff();
  o.cfl = config->GetCFL(MESH_0);
  o.adaptive = config->GetCFL_Adapt();
  if (o.adaptive) {
    cfl.resize(o.points);
    for (unsigned j = 0; j < 6; ++j) o.adapt[j] = config->GetCFL_AdaptParam(j);
    if (!config->OptionIsSet("OUTLIER_MITIGATION_PARAM") && config->GetnInner_Iter())
      o.historyLength = std::min(100ul, config->GetnInner_Iter() - 1);
  }
  o.dtMax = config->GetMax_DeltaTime();
  if (!(o.cfl > 0 && o.dtMax > 0))
    SU2_MPI::Error("CUDA_FLOW requires a positive CFL and maximum time step.", CURRENT_FUNCTION);
  o.maxUpdate = config->GetMaxUpdateFractionFlow();
  o.tolerance = config->GetLinear_Solver_Error();
  o.epsilon = EPS;
  o.residualPerVolume = flow.HasResidualPerVolume();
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
  auto* plan = flow.overset.get();
  o.overset = plan != nullptr;
  o.solvePoints = plan ? plan->SolveCount(false) : o.points;
  if (plan) {
    auto& out = mesh.overset;
    out.kind.resize(o.points);
    for (unsigned i = 0; i < o.points; ++i) out.kind[i] = plan->PointKind(i);
    if (plan->DonorTerms().size() > UINT_MAX) SU2_MPI::Error("Overset CSR exceeds CUDA index range.", CURRENT_FUNCTION);
    out.offsets.assign(plan->RowOffsets().begin(), plan->RowOffsets().end());
    out.receivers.assign(plan->ReceiverRows().begin(), plan->ReceiverRows().end());
    out.sources.reserve(out.offsets.back());
    out.weights.reserve(out.offsets.back());
    for (const auto& term : plan->DonorTerms()) {
      if (term.source > UINT_MAX) SU2_MPI::Error("Overset donor index exceeds CUDA index range.", CURRENT_FUNCTION);
      out.sources.push_back(term.source);
      out.weights.push_back(term.weight);
    }
    out.peers.resize(SU2_MPI::GetSize());
    size_t send = 0;
    for (int rank = 0; rank < SU2_MPI::GetSize(); ++rank) {
      auto& peer = out.peers[rank];
      const auto first = plan->SendPoints().begin() + send;
      peer.send.assign(first, first + plan->SendCount(rank));
      send += peer.send.size();
      peer.recv.resize(plan->RecvCount(rank));
      std::iota(peer.recv.begin(), peer.recv.end(), out.remote);
      out.remote += peer.recv.size();
    }
    // Use a private field so verification never advances the solution snapshot.
    if (config->GetVerifyOversetDCI()) {
      const auto width = dim + 2;
      su2activematrix probe(o.points, width);
      for (unsigned i = 0; i < o.points; ++i) {
        const auto gid = geometry->nodes->GetGlobalIndex(i);
        for (unsigned k = 0; k < width; ++k)
          probe(i,k) = k == 0 ? 1.0 : double(((gid + 37ul*k) * (7919ul*k + 113ul)) % 1000003ul) / 1000003.0;
      }
      out.probe.assign(probe.data(), probe.data() + probe.size());
      plan->Apply(probe);
      out.expected.assign(probe.data(), probe.data() + probe.size());
    }
    std::cout << "CUDA overset: rank=" << SU2_MPI::GetRank() << " solve=" << o.solvePoints
              << " receivers=" << out.receivers.size() << " terms=" << out.sources.size()
              << " remote_unique=" << out.remote << " snapshot=" << plan->UsesSnapshot()
              << " mixsur=" << plan->HasMixsur() << std::endl;
  }
  mesh.deviceWall = geometry->deviceWall;
  mesh.deviceMesh = geometry->deviceMesh;
  const bool residentMesh = mesh.deviceMesh && mesh.deviceMesh->volumesReady && o.devices == 1 && !distributed &&
                            !o.amgx && !o.periodic && o.luSgs != LuSgs::Line && mesh.deviceMesh->points == o.points;
  if (!residentMesh) {
    mesh.deviceMesh.reset();
    geometry->deviceMesh.reset();
  }
  if (!inc) o.gas = config->GetGas_ConstantND();
  if (inc) o.betaFactor = std::max(4.1, config->GetBeta_Factor());
  if (viscous) {
    o.buffetK = config->GetBuffet_k();
    o.buffetLambda = config->GetBuffet_lambda();
    o.areaRef = config->GetRefArea();
    buffet.resize(o.monitors + 1);
    o.sutherland = config->GetKind_ViscosityModel() == VISCOSITYMODEL::SUTHERLAND;
    o.mu = config->GetMu_ConstantND();
    o.muRef = config->GetMu_RefND();
    o.muTemperatureRef = config->GetMu_Temperature_RefND();
    o.muS = config->GetMu_SND();
    o.pr = config->GetPrandtl_Lam();
    o.prt = config->GetPrandtl_Turb();
    const bool validMu = o.sutherland ? o.muRef > 0 && o.muTemperatureRef > 0 && o.muS >= 0 : o.mu > 0;
    if (!(validMu && o.pr > 0 && o.prt > 0 && o.gas > 0))
      SU2_MPI::Error("CUDA_FLOW requires positive transport coefficients.", CURRENT_FUNCTION);
  }
  if (!residentMesh && (mesh.deviceWall || viscous || o.muscl || o.partitioned() || o.luSgs == LuSgs::Line))
    mesh.coord.resize(size_t(o.points) * dim);
  if (turb || config->GetKind_Species_Model() == SPECIES_MODEL::SPECIES_TRANSPORT) {
    aux = solvers[turb ? TURB_SOL : SPECIES_SOL];
    o.scalars = aux->GetnVar();
    if (!o.scalars || o.scalars > 8 || (turb && o.scalars != (o.sa ? 1u : 2u)))
      SU2_MPI::Error("Invalid CUDA_FLOW scalar count.", CURRENT_FUNCTION);
    const auto* initial = aux->GetNodes()->GetSolution().data();
    mesh.scalar.assign(initial, initial + size_t(o.points) * o.scalars);
    if (turb) {
      o.turbReducer = static_cast<CTurbSolver*>(aux)->UsesEdgeReducer();
      config->SetGlobalParam(config->GetKind_Solver(), RUNTIME_TURB_SYS);
      o.musclTurb = config->GetMUSCL();
      o.turbKappa = config->GetMUSCL_Kappa();
      config->SetGlobalParam(config->GetKind_Solver(), RUNTIME_FLOW_SYS);
      o.turbLimiter = makeLimiter(o.musclTurb ? config->GetKind_SlopeLimit_Turb() : LIMITER::NONE, length);
      o.scalarCfl = config->GetCFLRedCoeff_Turb();
      if (!(o.scalarCfl > 0)) SU2_MPI::Error("CUDA_FLOW requires positive CFL_REDUCTION_TURB.", CURRENT_FUNCTION);
      o.maxTurb = o.sa ? config->GetMaxUpdateFractionSA() : config->GetMaxUpdateFractionSST();
      o.scalarInf[0] = o.sa ? aux->GetNuTilde_Inf() : aux->GetTke_Inf();
      o.fixedTurb = o.overset && config->GetTurb_Fixed_Values();
      if (o.fixedTurb) {
        const auto* velocity = config->GetVelocity_FreeStreamND();
        const auto speed = GeometryToolbox::Norm(dim, velocity);
        if (speed == 0)
          SU2_MPI::Error("Far-field velocity is zero, cannot fix turbulence quantities to inflow values.", CURRENT_FUNCTION);
        for (unsigned d = 0; d < dim; ++d) o.fixedTurbDirection[d] = velocity[d] / speed;
        o.fixedTurbThreshold = config->GetTurb_Fixed_Values_MaxScalarProd();
      }
      if (o.sst) {
        o.scalarInf[1] = aux->GetOmega_Inf();
        if (!(o.scalarInf[0] > 0 && o.scalarInf[1] > 0 && std::isfinite(o.scalarInf[1])))
          SU2_MPI::Error("CUDA_FLOW SST requires positive freestream k and omega.", CURRENT_FUNCTION);
      }
      if (!(mesh.deviceWall && o.sst)) {
        mesh.eddy.resize(o.points);
        if (o.sst) mesh.blend.resize(o.points);
      }
      eddy.resize(o.points);
      flowTurb.resize(size_t(o.points) * o.scalars);
    } else {
      o.scalarCfl = config->GetCFLRedCoeff_Species();
      o.diffusion = config->GetDiffusivity_ConstantND();
      std::copy_n(config->GetSpecies_Init(), o.scalars, o.scalarInf);
    }
  }
  // SIMD Roe/MSW derive density and enthalpy from temperature, pressure and velocity.
  const bool simd = !o.lowMachCorrection && (o.scheme == FluxScheme::Roe || o.scheme == FluxScheme::Msw);
  o.reconVars = o.muscl ? (simd ? 1u : 3u) : 0u;
  if (o.muscl || o.musclTurb) o.reconstruction = gradientMethod(config->GetKind_Gradient_Method_Recon());
  o.gradient = viscous ? gradientMethod(config->GetKind_Gradient_Method()) : o.reconstruction;
  if (!o.muscl && !o.musclTurb) o.reconstruction = o.gradient;
  // Pure ghost edges do not contribute to owned rows. The opposite owner
  // supplies complete off-rank stencils after packing boundary data.
  std::vector<unsigned> edgeId;
  if (residentMesh) {
    o.edges = mesh.deviceMesh->edges;
    mesh.edges = mesh.deviceMesh->hostEdges;
    mesh.row = mesh.deviceMesh->hostRow;
    mesh.incident = mesh.deviceMesh->hostIncident;
  } else {
    edgeId.resize(o.edges);
    mesh.edges.reserve(o.edges);
    for (unsigned e = 0; e < o.edges; ++e) {
      if (geometry->edges->GetNode(e, 0) >= o.points && geometry->edges->GetNode(e, 1) >= o.points) continue;
      edgeId[e] = mesh.edges.size();
      mesh.edges.emplace_back();
      auto& edge = mesh.edges.back();
      edge.left = geometry->edges->GetNode(e, 0);
      edge.right = geometry->edges->GetNode(e, 1);
      std::copy_n(geometry->edges->GetNormal(e), dim, edge.normal);
    }
    o.edges = mesh.edges.size();
  }
  if (!residentMesh) mesh.volume.resize(o.points);
  if (o.periodic) mesh.fullVolume.resize(o.points);
  auto uses = [&](Limiter::Kind kind) { return o.flowLimiter.kind == kind || o.turbLimiter.kind == kind; };
  if (!mesh.deviceWall && (turb || uses(Limiter::Kind::Wall) || o.dissipation == RoeDissipation::FD ||
                           o.dissipation == RoeDissipation::FDDucros)) mesh.distance.resize(o.points);
  if (o.dissipation == RoeDissipation::NTS || o.ducros()) mesh.maxLength.resize(o.points);
  if (uses(Limiter::Kind::Sharp)) mesh.sharp.resize(o.points);
  if (o.scheme == FluxScheme::Msw || o.scheme == FluxScheme::Jst || o.scheme == FluxScheme::JstKe)
    mesh.physical.resize(o.points);
  if (!residentMesh) {
    mesh.row.resize(o.points + 1);
    mesh.incident.reserve(2ul * o.edges);
  }
  for (unsigned i = 0; i < o.points; ++i) {
    if (!mesh.coord.empty()) std::copy_n(geometry->nodes->GetCoord(i), dim, mesh.coord.data() + size_t(i) * dim);
    if (!mesh.distance.empty()) mesh.distance[i] = geometry->nodes->GetWall_Distance(i);
    if (!mesh.maxLength.empty()) mesh.maxLength[i] = geometry->nodes->GetMaxLength(i);
    if (!mesh.sharp.empty()) mesh.sharp[i] = geometry->nodes->GetSharpEdge_Distance(i);
    if (turb && !mesh.eddy.empty()) {
      if (o.sst) mesh.blend[i] = aux->GetNodes()->GetF1blending(i);
      mesh.eddy[i] = aux->GetNodes()->GetmuT(i);
    }
    if (!mesh.physical.empty()) mesh.physical[i] = geometry->nodes->GetPhysicalBoundary(i);
    if (!residentMesh) mesh.volume[i] = geometry->nodes->GetVolume(i);
    if (o.periodic) mesh.fullVolume[i] = mesh.volume[i] + geometry->nodes->GetPeriodicVolume(i);
    if (!residentMesh && !(mesh.volume[i] > 0))
      SU2_MPI::Error("CUDA_FLOW requires positive control volumes.", CURRENT_FUNCTION);
    if (!residentMesh) {
      for (unsigned j = 0; j < geometry->nodes->GetnPoint(i); ++j) {
        const int e = edgeId[geometry->nodes->GetEdge(i, j)];
        mesh.incident.push_back(mesh.edges[e].left == i ? e + 1 : -(e + 1));
      }
      mesh.row[i + 1] = mesh.incident.size();
    }
  }

#ifdef HAVE_MPI
  if (distributed && turb) {
    // CTurbSolver selects a different nonconservative diffusion Jacobian
    // when natural coloring wastes the last chunk. Do that test on the
    // whole graph as in a one-thread reference, never per local subdomain.
    // Every undirected edge contributes two owned incident entries globally.
    unsigned long long degreeSum = mesh.incident.size();
    MPI_Allreduce(MPI_IN_PLACE, &degreeSum, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, SU2_MPI::GetComm());
    const auto edges = degreeSum / 2;
    const auto group = config->GetEdgeColoringGroupSize();
    const auto padded = group * ((edges + group - 1) / group);
    o.turbReducer = double(edges) / padded < COLORING_EFF_THRESH;
  }
#endif

  monitoring.assign(geometry->GetnMarker(), -1);
  std::vector<std::vector<unsigned>> periodicAt(o.periodic ? o.points : 0);
  if (o.periodic) mesh.periodicNode.resize(o.points);
  mesh.boundary.resize(o.points + 1);
  for (unsigned m = 0; m < geometry->GetnMarker(); ++m) {
    const auto kind = config->GetMarker_All_KindBC(m);
    if (kind == SEND_RECEIVE && distributed) continue;
    const auto& tag = config->GetMarker_All_TagBound(m);
    const bool periodic = kind == PERIODIC_BOUNDARY;
    if (periodic) {
      if (!geometry->GetnVertex(m))
        SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC requires nonempty matched markers.", CURRENT_FUNCTION);
      const auto* angles = config->GetPeriodicRotAngles(tag);
      const auto* center = config->GetPeriodicRotCenter(tag);
      for (unsigned d = 0; d < 3; ++d)
        if (!std::isfinite(angles[d]) || !std::isfinite(center[d]))
          SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC requires finite rotation angles and center.", CURRENT_FUNCTION);
      if (config->GetMarker_All_Monitoring(m))
        SU2_MPI::Error("CUDA_FLOW does not support monitored periodic markers.", CURRENT_FUNCTION);
    }
    const bool noSlip = viscous && (kind == HEAT_FLUX || kind == ISOTHERMAL || kind == HEAT_TRANSFER);
    const bool solid = noSlip || kind == EULER_WALL;
    o.slip |= kind == EULER_WALL || kind == SYMMETRY_PLANE;
    const bool supersonicInlet = kind == SUPERSONIC_INLET;
    const bool supersonicOutlet = kind == SUPERSONIC_OUTLET;
    const bool open = kind == INLET_FLOW || kind == OUTLET_FLOW || supersonicInlet || supersonicOutlet;
    if (open && (inc || (aux && !turb) || config->GetInlet_Profile_From_File() ||
                 (kind == INLET_FLOW && config->GetKind_Inlet() != INLET_TYPE::TOTAL_CONDITIONS &&
                  config->GetKind_Inlet() != INLET_TYPE::MASS_FLOW)))
      SU2_MPI::Error("CUDA_FLOW supports compressible TOTAL_CONDITIONS, MASS_FLOW and supersonic inlets and "
                     "pressure or supersonic outlets without species or inlet files.", CURRENT_FUNCTION);
    if (!solid && !open && kind != FAR_FIELD && !periodic && kind != SYMMETRY_PLANE && kind != OVERSET_BOUNDARY)
      SU2_MPI::Error("Unsupported CUDA_FLOW boundary. See Docs/GPU.md.", CURRENT_FUNCTION);
    if (noSlip) {
      if (config->GetMarker_All_PyCustom(m) || config->GetWallRoughnessProperties(tag).first != WALL_TYPE::SMOOTH)
        SU2_MPI::Error("CUDA_FLOW requires smooth stationary walls with prescribed thermal data.", CURRENT_FUNCTION);
      if (aux && !turb) {
        for (unsigned k = 0; k < o.scalars; ++k) {
          if (config->GetWall_SpeciesType(tag, k) != WALL_SPECIES_TYPE::FLUX || config->GetWall_SpeciesVal(tag, k) != 0)
            SU2_MPI::Error("CUDA_FLOW requires zero species flux at walls.", CURRENT_FUNCTION);
        }
      }
    }
    if (solid && config->GetMarker_All_Monitoring(m)) {
      if (!(o.forceRef > 0 && o.lengthRef > 0))
        SU2_MPI::Error("CUDA_FLOW needs positive force and length references for monitored walls.", CURRENT_FUNCTION);
      for (unsigned a = 0; a < o.monitors; ++a) {
        if (config->GetMarker_Monitoring_TagBound(a) == config->GetMarker_All_TagBound(m)) {
          monitoring[m] = a;
          break;  // Match FindMonitoringIndex for repeated objective markers.
        }
      }
    }
    double heatFlux = 0;
    if (kind == HEAT_FLUX) {
      heatFlux = config->GetWall_HeatFlux(tag) / config->GetHeat_Flux_Ref();
      if (config->GetIntegrated_HeatFlux()) heatFlux /= geometry->GetSurfaceArea(config, m);
    }
    for (unsigned long v = 0; v < geometry->GetnVertex(m); ++v) {
      auto* vertex = geometry->vertex[m][v];
      su2gpu::Face face{};
      face.node = vertex->GetNode();
      if (face.node >= o.points) continue;
      face.monitor = monitoring[m];
      face.wall = solid || kind == SYMMETRY_PLANE;
      face.noSlip = noSlip;
      if (face.noSlip && o.sst && mesh.deviceWall) {
        face.wallIndex = wallVertices.size();
        wallVertices.emplace_back(m, v);
      }
      std::copy_n(vertex->GetNormal(), dim, face.normal);
      std::copy_n(geometry->nodes->GetCoord(face.node), dim, face.coord);
      using B = su2gpu::Boundary;
      face.kind = kind == OVERSET_BOUNDARY ? B::Overset : periodic ? B::Periodic : face.wall ? B::Slip : B::Far;
      face.area = sqrt(std::inner_product(face.normal, face.normal + dim, face.normal, 0.0));
      if (periodic) {
        const long donor = vertex->GetDonorPoint();
        const long donorMarker = vertex->GetDonorMarker();
        const long donorVertex = vertex->GetDonorVertex();
        const int periodicIndex = config->GetMarker_All_PerBound(m) - 1;
        const bool remote = vertex->GetDonorProcessor() != SU2_MPI::GetRank();
        if (donor < 0 || periodicIndex < 0 || periodicIndex >= static_cast<int>(2 * o.periodicPairs) ||
            vertex->GetDonorProcessor() < 0 || vertex->GetDonorProcessor() >= SU2_MPI::GetSize())
          SU2_MPI::Error("Invalid periodic donor or pair.", CURRENT_FUNCTION);
        if (!remote && (static_cast<unsigned long>(donor) >= o.points || donor == static_cast<long>(face.node) ||
            donorMarker < 0 || donorMarker == m || static_cast<unsigned long>(donorMarker) >= geometry->GetnMarker() ||
            config->GetMarker_All_KindBC(static_cast<unsigned short>(donorMarker)) != PERIODIC_BOUNDARY || donorVertex < 0 ||
            static_cast<unsigned long>(donorVertex) >= geometry->GetnVertex(static_cast<unsigned short>(donorMarker))))
          SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC requires local one-to-one donor pairs.", CURRENT_FUNCTION);
        // SU2 lists all first markers, then the corresponding second markers.
        face.pair = periodicIndex % o.periodicPairs;
        if (std::find(periodicAt[face.node].begin(), periodicAt[face.node].end(), face.pair) !=
            periodicAt[face.node].end())
          SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC permits only one face per pair at a corner.", CURRENT_FUNCTION);
        periodicAt[face.node].push_back(face.pair);
        if (!remote) {
          if (config->GetMarker_All_PerBound(static_cast<unsigned short>(donorMarker)) - 1 !=
              static_cast<int>((periodicIndex + o.periodicPairs) % (2 * o.periodicPairs)))
            SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC donor belongs to a different pair.", CURRENT_FUNCTION);
          const auto* match = geometry->vertex[donorMarker][donorVertex];
          if (match->GetNode() != static_cast<unsigned long>(donor) || match->GetDonorPoint() != static_cast<long>(face.node) ||
              match->GetDonorProcessor() != SU2_MPI::GetRank() || match->GetDonorMarker() != static_cast<long>(m) ||
              match->GetDonorVertex() != static_cast<long>(v))
            SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC requires reciprocal donor pairs.", CURRENT_FUNCTION);
        }
        auto storeRotation = [&](const double* periodicAngles, double* matrix) {
          if (dim == 2) {
            double rotation[2][2];
            GeometryToolbox::RotationMatrix(periodicAngles[2], rotation);
            for (unsigned row = 0; row < 2; ++row)
              for (unsigned col = 0; col < 2; ++col) matrix[row * 3 + col] = rotation[row][col];
          } else {
            double rotation[3][3];
            GeometryToolbox::RotationMatrix(periodicAngles[0], periodicAngles[1], periodicAngles[2], rotation);
            for (unsigned row = 0; row < 3; ++row)
              for (unsigned col = 0; col < 3; ++col) matrix[row * 3 + col] = rotation[row][col];
          }
        };
        const auto* angles = config->GetPeriodicRotAngles(tag);
        storeRotation(angles, face.rotation);
        const double inverse[] = {-angles[0], -angles[1], -angles[2]};
        storeRotation(inverse, face.donorRotation);
        face.rotating = GeometryToolbox::HasRotation(config->GetPeriodicRotAngles(tag));
        const auto* center = config->GetPeriodicRotCenter(tag);
        const auto* translation = config->GetPeriodicTranslation(tag);
        const auto* donorCoord = remote ? nullptr : geometry->nodes->GetCoord(donor);
        double distance2 = 0, expected[3]{};
        for (unsigned d = 0; d < dim; ++d) {
          if (!std::isfinite(translation[d]))
            SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC requires finite translation.", CURRENT_FUNCTION);
          expected[d] = translation[d] + (face.rotating ? center[d] : face.coord[d]);
          if (face.rotating)
            for (unsigned k = 0; k < dim; ++k)
              expected[d] += face.rotation[d * 3 + k] * (face.coord[k] - center[k]);
          if (!remote) {
            const double delta = expected[d] - donorCoord[d];
            distance2 += delta * delta;
          }
        }
        if (!(distance2 <= 1e-12))
          SU2_MPI::Error("CUDA_FLOW MARKER_PERIODIC donor coordinates do not match the periodic transform.",
                         CURRENT_FUNCTION);
        mesh.periodicNode[face.node] = true;
        face.passive = static_cast<unsigned>(periodicIndex) < o.periodicPairs;
        face.neighbor = static_cast<unsigned>(donor);
#ifdef HAVE_MPI
        if (remote) face.neighbor = partition.donor(vertex->GetDonorProcessor(), donor, face, expected);
#endif
      }
      if (kind == HEAT_FLUX) {
        face.kind = B::HeatFlux;
        face.value = heatFlux;
      } else if (kind == ISOTHERMAL) {
        face.kind = B::Temperature;
        face.temperature = config->GetIsothermal_Temperature(tag) / config->GetTemperature_Ref();
        face.neighbor = vertex->GetNormal_Neighbor();
        const auto* coord = geometry->nodes->GetCoord(face.neighbor);
        double unit[3]{};
        for (unsigned d = 0; d < dim; ++d) unit[d] = face.normal[d] / face.area;
        face.normalDistance = GeometryToolbox::NormalDistance(dim, unit, coord, face.coord);
        if (!(face.normalDistance > 0 && face.temperature > 0))
          SU2_MPI::Error("Isothermal walls require positive temperature and normal distance.", CURRENT_FUNCTION);
      } else if (kind == HEAT_TRANSFER) {
        face.kind = B::HeatTransfer;
        face.temperature = config->GetWall_HeatTransfer_Temperature(tag) / config->GetTemperature_Ref();
        face.value = config->GetWall_HeatTransfer_Coefficient(tag) * config->GetTemperature_Ref() /
                     config->GetHeat_Flux_Ref();
      } else if (kind == INLET_FLOW || supersonicInlet) {
        face.kind = supersonicInlet ? B::SupersonicInlet : B::Inlet;
        face.massFlow = kind == INLET_FLOW && config->GetKind_Inlet() == INLET_TYPE::MASS_FLOW;
        if (face.massFlow) {
          face.value = flow.GetInletPtotal(m, v) / config->GetVelocity_Ref();
          face.temperature = flow.GetInletTtotal(m, v) / config->GetDensity_Ref();
        } else {
          face.value = flow.GetInletPtotal(m, v) / config->GetPressure_Ref();
          face.temperature = flow.GetInletTtotal(m, v) / config->GetTemperature_Ref();
        }
        face.atWall = !supersonicInlet && geometry->nodes->GetViscousBoundary(face.node);
        double mag = 0;
        bool finiteVelocity = true;
        for (unsigned d = 0; d < dim; ++d) {
          face.direction[d] = !supersonicInlet && config->GetInletUseNormal() ?
                              face.normal[d] : flow.GetInletFlowDir(m, v, d);
          if (supersonicInlet) face.direction[d] /= config->GetVelocity_Ref();
          mag += face.direction[d] * face.direction[d];
          finiteVelocity &= std::isfinite(face.direction[d]);
        }
        const bool validValue = face.massFlow ? face.value >= 0 : face.value > 0;
        if (!((supersonicInlet || mag > 0) && validValue && face.temperature > 0 && face.area > 0 && finiteVelocity))
          SU2_MPI::Error("Invalid CUDA_FLOW inlet state or direction.", CURRENT_FUNCTION);
        if (!supersonicInlet)
          for (unsigned d = 0; d < dim; ++d) face.direction[d] /= sqrt(mag);
        if (turb) std::copy_n(config->GetInlet_TurbVal(tag), o.scalars, face.turb);
      } else if (kind == OUTLET_FLOW || supersonicOutlet) {
        face.kind = supersonicOutlet ? B::SupersonicOutlet : B::Outlet;
        if (!supersonicOutlet) face.value = config->GetOutlet_Pressure(tag) / config->GetPressure_Ref();
        if (!(face.area > 0) || (!supersonicOutlet && !(face.value > 0)))
          SU2_MPI::Error("Invalid outlet pressure or area.", CURRENT_FUNCTION);
      }
      if (face.noSlip && o.sst) {
        if (plan && plan->UsesSnapshot()) face.oversetSpacing = plan->GetSSTWallSpacing(m, v);
        // With resident wall distances the geometric value is computed
        // only after device upload, including the all-wall-neighbor case.
        if (!mesh.deviceWall) {
          face.spacing = vertex->GetNearestNeighborDistance();
          if (!(face.spacing > 0)) SU2_MPI::Error("SST needs positive wall spacing.", CURRENT_FUNCTION);
        }
      } else if (viscous && (kind == FAR_FIELD || supersonicOutlet) && o.steps) {
        const auto* neighbor = geometry->nodes->GetCoord(vertex->GetNormal_Neighbor());
        for (unsigned d = 0; d < dim; ++d) face.spacing += pow(face.coord[d] - neighbor[d], 2);
        face.spacing = sqrt(face.spacing);
      }
      if (face.wall && !face.noSlip) {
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
      if (plan && plan->HasMixsur()) {
        // Keep the original slot until the stable node sort below.
        face.pair = mesh.mixsur.size();
        auto& out = mesh.mixsur.emplace_back();
        if (face.monitor >= 0) {
          const auto& w = plan->Weight(m, v);
          out.area = w.area;
          for (int d = 0; d < 3; ++d) {
            out.normal[d] = w.normal[d];
            out.first[d] = w.first[d];
            for (int j = 0; j < 3; ++j) out.tensor[d][j] = w.tensor[d][j];
          }
        }
      }
      mesh.faces.push_back(face);
    }
  }
  if (mesh.faces.size() >= UINT_MAX) SU2_MPI::Error("Too many CUDA_FLOW boundary vertices.", CURRENT_FUNCTION);
  o.faces = mesh.faces.size();
  std::partial_sum(mesh.boundary.begin(), mesh.boundary.end(), mesh.boundary.begin());
  std::stable_sort(mesh.faces.begin(), mesh.faces.end(), [](const auto& a, const auto& b) { return a.node < b.node; });

  if (!mesh.mixsur.empty()) {
    auto weights = std::move(mesh.mixsur);
    mesh.mixsur.resize(o.faces);
    for (size_t j = 0; j < o.faces; ++j) mesh.mixsur[j] = weights[mesh.faces[j].pair];
  }
  loads.resize((o.monitors + 1) * (viscous ? 3 : 1));
  dt.resize(o.points);
  const double* initial = flow.GetNodes()->GetSolution().data();
  // A cold start may include a local intake state or user-supplied fields.
  // Compare the actual owned rows before broadcasting the first one. Leave
  // partitioning and restart paths on the original per-node upload.
  bool uniform = !config->GetRestart() && !config->GetRestart_Flow() && !config->GetSubsonicEngine() &&
                 !distributed && o.devices == 1 && !o.amgx;
  if (uniform) {
    int different = 0;
    SU2_OMP(parallel for schedule(static) reduction(|:different) if(o.points > 32768))
    for (unsigned i = 1; i < o.points; ++i) {
      different |= std::memcmp(initial, initial + size_t(i) * (dim + 2), sizeof(double) * (dim + 2)) != 0;
      if (o.scalars)
        different |= std::memcmp(mesh.scalar.data(), mesh.scalar.data() + size_t(i) * o.scalars,
                                 sizeof(double) * o.scalars) != 0;
    }
    uniform = !different;
  }
  if (uniform) {
    mesh.initializeSolution = true;
    std::copy_n(initial, geometry->GetnDim() + 2, mesh.initialState.flow);
    if (o.scalars) std::copy_n(mesh.scalar.data(), o.scalars, mesh.initialState.scalar);
  }
#ifdef HAVE_MPI
  std::vector<double> state;
  if (distributed || o.amgx) {
    partition.extend(o, mesh, dim, initial, state);
    initial = state.data();
    rowStart = mesh.offsets[o.mpiRank];
  }
#endif
  if (residentMesh) su2gpu::ReleaseDeviceMeshWorkspace(*mesh.deviceMesh);
  const auto deviceStart = Clock::now();
  device = su2gpu::MakeEuler(dim, mesh, o, initial);
  const auto* timing = std::getenv("SU2_CUDA_WALL_TIMING");
  if (timing && !std::strcmp(timing, "1")) {
    using Milliseconds = std::chrono::duration<double, std::milli>;
    std::cerr << "CUDA setup rank=" << o.mpiRank << " host_pack " << Milliseconds(deviceStart - packStart).count()
              << " ms, device_setup " << Milliseconds(Clock::now() - deviceStart).count() << " ms" << std::endl;
  }
  if (!device) SU2_MPI::Error("Insufficient visible CUDA devices or unsupported partition.", CURRENT_FUNCTION);
  if (SU2_MPI::GetRank() != MASTER_NODE) return;
  std::cout << (uniform ? "CUDA initial state: uniform broadcast." : "CUDA initial state: per-node upload.") << std::endl;
  if (residentMesh) std::cout << "CUDA mesh: solver reused resident geometry." << std::endl;
  if (o.checkLinearResidual) std::cout << "CUDA true linear residual check enabled" << std::endl;
  if (o.amgx) {
    if (o.amgx == 2)
      std::cout << "CUDA AmgX " << (o.compactAmgx ? "COMPACT" : "DEFAULT") << ": SIZE_"
                << static_cast<unsigned>(o.amgxAggregateSize) << ", device_alloc_scaling_factor="
                << (o.compactAmgx ? "0" : "default") << std::endl;
    const char* preconditioner = o.amgx == 2 ? "AMG" : "block Jacobi";
    std::cout << "CUDA AmgX flow FGMRES/" << preconditioner;
    if (turb) {
      std::cout << (o.amgxTurb ? ", AmgX " : ", native ") << (o.sa ? "SA" : "SST") << " turbulence";
      if (o.amgxTurb)
        std::cout << " FGMRES/" << preconditioner;
      else
        std::cout << " solver";
    }
    std::cout << std::endl;
  }
  if (distributed) std::cout << "CUDA MPI partitions: " << o.devices << std::endl;
  else if (o.devices > 1) std::cout << "CUDA partitions: " << o.devices << std::endl;
  const char* model = inc ? "INC_EULER" : o.sst ? "RANS-SST" : o.sa ? "RANS-SA" :
                      aux ? "NAVIER_STOKES+SPECIES" : viscous ? "NAVIER_STOKES" : "Euler";
  const char* const fluxNames[] = {"ROE", "AUSM", "AUSMPLUSUP", "HLLC", "SW", "MSW", "JST", "JST_KE"};
  std::cout << "CUDA resident " << model << " (" << dim << "D, " << geometry->GetGlobal_nPointDomain() << " points, " << o.edges << (distributed ? " rank-0 edges, " : " edges, ")
            << (inc ? "FDS" : fluxNames[static_cast<unsigned>(o.scheme)]) << ", "
            << (o.steps ? (restarted ? "implicit RESTARTED_FGMRES" : "implicit FGMRES") : "explicit");
  if (o.steps) {
    if (o.amgx == 2)
      std::cout << "/AmgX AMG";
    else if (o.ilu)
      std::cout << (o.devices > 1 ? "/partition block-Jacobi ILU(0)" : "/ILU(0)");
    else if (o.luSgs != su2gpu::LuSgs::None)
      std::cout << (o.devices > 1 ? "/partition block-Jacobi LU-SGS(" : "/LU-SGS(")
                << luSgsName(o.luSgs) << ")";
    else
      std::cout << "/Jacobi";
    std::cout << ", window " << o.window << ", max " << o.steps;
  }
  if (o.adaptive) std::cout << ", adaptive CFL";
  std::cout << (o.muscl ? ", MUSCL" : "")
            << (o.musclTurb ? ", MUSCL_TURB" : "") << ")" << std::endl;
}

void CEulerGPU::Step() {
  su2gpu::Report r{};
  su2gpu::ScalarReport extra{};
  device->Step(r, loads.data(), aux ? &extra : nullptr, viscous ? buffet.data() : nullptr,
               config->GetInnerIter() > config->GetLimiterIter());
  if (r.failed)
    SU2_MPI::Error("CUDA_FLOW encountered an invalid state, residual or linear solve. Check the mesh and reduce CFL.",
                   CURRENT_FUNCTION);
  // Translate the winning rank-contiguous indices to original mesh IDs.
  double maxima[13][4]{};
  const unsigned nf = geometry->GetnDim() + 2, nt = aux ? aux->GetnVar() : 0;
  for (unsigned k = 0; k < nf + nt; ++k) {
    const unsigned i = (k < nf ? r.location[k] : extra.location[k-nf]) - rowStart;
    if (i >= geometry->GetnPointDomain()) continue;
    maxima[k][0] = geometry->nodes->GetGlobalIndex(i);
    for (unsigned d = 0; d < geometry->GetnDim(); ++d) maxima[k][d+1] = geometry->nodes->GetCoord(i,d);
  }
#ifdef HAVE_MPI
  if (SU2_MPI::GetSize() > 1)
    MPI_Allreduce(MPI_IN_PLACE, maxima, 4 * (nf + nt), MPI_DOUBLE, MPI_SUM, SU2_MPI::GetComm());
#endif
  for (unsigned k = 0; k < nf + nt; ++k) {
    auto& solver = k < nf ? flow : *aux;
    const unsigned v = k < nf ? k : k - nf;
    solver.Residual_RMS[v] = k < nf ? r.rms[v] : extra.rms[v];
    if (solver.HasResidualPerVolume()) {
      const double squares = k < nf ? r.volumeSquares[v] : extra.volumeSquares[v];
      if (!std::isfinite(squares))
        SU2_MPI::Error("Invalid control volume or non-finite CUDA RMS_RES_PER_VOLUME.", CURRENT_FUNCTION);
      solver.Residual_RMS_PerVolume[v] = std::sqrt(squares / r.solvePoints);
    }
    solver.Residual_Max[v] = k < nf ? r.maximum[v] : extra.maximum[v];
    solver.Point_Max[v] = static_cast<unsigned long>(maxima[k][0]);
    for (unsigned d = 0; d < geometry->GetnDim(); ++d) solver.Point_Max_Coord(v,d) = maxima[k][d+1];
  }
  /*--- SetTime_Step reports the raw minimum before overriding the local
   * CFL with UNST_CFL_NUMBER (zero for fixed dt) and the maximum with dt. ---*/
  const bool physical = config->GetTime_Marching() == TIME_MARCHING::TIME_STEPPING;
  flow.Min_Delta_Time = physical && config->GetTimeIter() ? 0.0 : r.dtMin;
  flow.Max_Delta_Time = physical ? config->GetDelta_UnstTime() : r.dtMax;
  if (config->GetCFL_Adapt()) {
    flow.Min_CFL_Local = r.cfl.minimum;
    flow.Max_CFL_Local = r.cfl.maximum;
    flow.Avg_CFL_Local = r.cfl.sum / geometry->GetGlobal_nPointDomain();
  } else {
    flow.SetCFL_Local_Stats(config->GetCFL(MESH_0));
  }
  if (config->GetKind_TimeIntScheme_Flow() == EULER_IMPLICIT) {
    if (turb) {
      aux->SetIterLinSolver(extra.linearSteps);
      aux->SetResLinSolver(extra.linearResidual);
    }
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
  const auto count = config->GetnMarker_Monitoring();
  const auto* pressure = loads.data() + (viscous ? count + 1 : 0);
  auto publishFlow = [&](auto& solver) {
    auto single = [](auto& x) -> auto& { return x; };
    publish(solver.TotalCoeff, loads[count], single);
    publish(solver.AllBoundInvCoeff, pressure[count], single);
    if (viscous) publish(solver.AllBoundViscCoeff, pressure[2 * count + 1], single);
    for (unsigned i = 0; i < count; ++i) {
      auto at = [i](auto* x) -> auto& { return x[i]; };
      publish(solver.SurfaceCoeff, loads[i], at);
      publish(solver.SurfaceInvCoeff, pressure[i], at);
      if (viscous) publish(solver.SurfaceViscCoeff, pressure[count + 1 + i], at);
    }
    for (unsigned m = 0; m < monitoring.size(); ++m) {
      if (monitoring[m] < 0) continue;
      auto at = [m](auto* x) -> auto& { return x[m]; };
      publish(solver.InvCoeff, pressure[monitoring[m]], at);
      if (viscous) publish(solver.ViscCoeff, pressure[count + 1 + monitoring[m]], at);
    }
  };
  if (inc) publishFlow(static_cast<CIncEulerSolver&>(flow));
  else publishFlow(static_cast<CEulerSolver&>(flow));
  if (viscous) {
    auto& ns = static_cast<CNSSolver&>(flow);
    ns.Total_Buffet_Metric = buffet.back();
    std::copy_n(buffet.begin(), count, ns.Surface_Buffet_Metric.begin());
    for (unsigned m = 0; m < monitoring.size(); ++m)
      if (monitoring[m] >= 0) ns.Buffet_Metric[m] = buffet[monitoring[m]];
  }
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
  device->Download(nodes->GetSolution().data(), &flow.LinSysRes[0], dt.data(),
                   aux ? aux->GetNodes()->GetSolution().data() : nullptr, aux ? &aux->LinSysRes[0] : nullptr,
                   turb ? eddy.data() : nullptr, dissipation.empty() ? nullptr : dissipation.data(),
                   cfl.empty() ? nullptr : cfl.data(), turb ? flowTurb.data() : nullptr);
  if (config->GetTime_Domain()) device->EndTimeStep();
  for (size_t i = 0; i < cfl.size(); ++i) {
    nodes->SetLocalCFL(i, cfl[i]);
    if (aux) aux->GetNodes()->SetLocalCFL(i, cfl[i] * (turb ? config->GetCFLRedCoeff_Turb()
                                                          : config->GetCFLRedCoeff_Species()));
  }
  if (aux) {
    const double ratio = !turb ? config->GetCFLRedCoeff_Species() :
                         config->GetTimeIter() && (cfl.empty() || !config->GetInnerIter()) ? 1.0 : config->GetCFLRedCoeff_Turb();
    for (unsigned i = 0; i < dt.size(); ++i) {
      aux->GetNodes()->SetDelta_Time(i, ratio * dt[i]);
      if (turb) {
        // The flow output sweep precedes the segregated turbulence update.
        auto* t = aux->GetNodes();
        const size_t j = i * aux->GetnVar();
        t->SetmuT(i, flowTurb[j]);
        if (aux->GetnVar() == 2) std::swap(t->GetSolution().data()[j], flowTurb[j + 1]);
      }
    }
  }
  for (unsigned i = 0; i < dt.size(); ++i) nodes->SetDelta_Time(i, dt[i]);
  /*--- Refresh derived fields for SU2's existing output writers only. ---*/
  if (SU2_MPI::GetSize() > 1) {
    for (auto* solver : {&flow, aux}) if (solver) {
      solver->RefreshOutputHalo(geometry, config);
    }
  }
  flow.Preprocessing(geometry, solvers, config, MESH_0, NO_RK_ITER, RUNTIME_FLOW_SYS, true);
  if (turb) {
    auto* t = aux->GetNodes();
    for (size_t i = 0; i < dt.size(); ++i) {
      t->SetmuT(i, eddy[i]);
      if (aux->GetnVar() == 2) std::swap(t->GetSolution().data()[2 * i], flowTurb[2 * i + 1]);
    }
  }
  if (viscous) {
    // Host preprocessing has no access to the previous sweep's gradients.
    for (size_t i = 0; i < dissipation.size(); ++i) nodes->SetRoe_Dissipation(i, dissipation[i]);
    flow.Pressure_Forces(geometry, config);
    flow.Friction_Forces(geometry, config);
    if (!wallVertices.empty()) {
      // Use the stress from this output sweep. The spacing never leaves the
      // device, and corners with different marker normals have separate slots.
      auto& ns = static_cast<CNSSolver&>(flow);
      std::vector<double> units(wallVertices.size());
      for (size_t a = 0; a < wallVertices.size(); ++a) {
        const auto [m, k] = wallVertices[a];
        const auto i = geometry->vertex[m][k]->GetNode();
        const double rho = nodes->GetDensity(i);
        const double uTau = std::sqrt(std::abs(ns.GetWallShearStress(m, k)) / rho);
        units[a] = uTau * rho / nodes->GetLaminarViscosity(i);
      }
      device->ScaleWallUnits(units);
      for (size_t a = 0; a < wallVertices.size(); ++a) {
        const auto [m, k] = wallVertices[a];
        ns.YPlus[m][k] = units[a];
      }
    }
    return;
  }
  const double q = flow.GetReferenceDynamicPressure();
  for (unsigned m = 0; m < geometry->GetnMarker(); ++m) {
    if (config->GetMarker_All_KindBC(m) != EULER_WALL) continue;
    for (unsigned long v = 0; v < geometry->GetnVertex(m); ++v) {
      const auto i = geometry->vertex[m][v]->GetNode();
      (inc ? static_cast<CIncEulerSolver&>(flow).CPressure : static_cast<CEulerSolver&>(flow).CPressure)[m][v] = (nodes->GetPressure(i) - flow.GetPressure_Inf()) / q;
    }
  }
}
