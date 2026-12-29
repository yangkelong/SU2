/*!
 * \file CEulerGPU.hpp
 * \brief Interface between SU2 and the device-resident finite-volume Euler iteration.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <memory>
#include <vector>
#include <utility>

namespace su2wall { struct DeviceWall; }

class CConfig;
class CGeometry;
class CEulerSolver;
class CSolver;

namespace su2gpu {

struct DeviceMesh;

struct Edge {
  unsigned left, right;
  double normal[3];
};

enum class Boundary { Far, Slip, HeatFlux, Temperature, HeatTransfer, Inlet, Outlet, SupersonicInlet, SupersonicOutlet, Overset, Periodic };

struct Face {
  Boundary kind;
  unsigned neighbor;
  bool atWall;
  unsigned wallIndex;  // Owned no-slip output slot, preserved by sorting and partitioning.
  double value, temperature, direction[3], turb[2], area, normalDistance;
  unsigned node, pair;
  int monitor;
  bool wall, noSlip, massFlow, passive, rotating;
  double spacing;
  double normal[3], unit[3], coord[3], arm[3];
  double rotation[9], donorRotation[9];
  // Local off-wall edge for lagged SST omega only. A zero value selects
  // the standard geometric spacing, which is always used for Y+.
  double oversetSpacing;
};

/*--- Signed edge indices are one-based, positive at the left node. Boundary
 * faces are grouped by node, preserving SU2's marker order at corners. ---*/
struct PeerRows {
  std::vector<unsigned> send, recv, sendEnd, recvEnd;
};

struct InitialState {
  double flow[5]{};
  double scalar[8]{};
};

struct MixsurWeight {
  double area{}, normal[3]{}, first[3]{}, tensor[3][3]{};
};

/* Point IDs are local to the final partition. Sources >= owned address
 * deduplicated receive slots, independent of the face/edge halo. */
struct OversetPlan {
  std::vector<unsigned char> kind;
  std::vector<unsigned> receivers, offsets, sources;
  std::vector<double> weights;
  std::vector<PeerRows> peers;
  unsigned remote = 0;
  // Optional two-component verification field and CPU projection.
  std::vector<double> probe, expected;
};

struct Mesh {
  OversetPlan overset;
  std::vector<MixsurWeight> mixsur;
  bool initializeSolution = false;
  InitialState initialState;
  std::shared_ptr<DeviceMesh> deviceMesh;
  std::shared_ptr<const su2wall::DeviceWall> deviceWall;
  std::vector<PeerRows> peers;
  std::vector<unsigned> offsets, globalRows;
  std::vector<unsigned char> periodicNode, physical;
  std::vector<Edge> edges;
  std::vector<Face> faces;
  std::vector<unsigned> row, boundary;
  std::vector<int> incident;
  std::vector<double> volume, fullVolume, coord, distance, sharp, maxLength, scalar, eddy, blend;
};

enum class Gradient { GreenGauss, LeastSquares, Weighted };
enum class FluxScheme { Roe, Ausm, AusmUp, Hllc, Sw, Msw, Jst, JstKe };

enum class RoeDissipation { Standard, FD, NTS, FDDucros, NTSDucros };
enum class LuSgs { None, Multicolor, Level, Line, Jacobi, Ras };

struct Limiter {
  enum class Kind { None, VanAlbada, Venkat, Wang, Barth, R3, R4, R5, Sharp, Wall };
  Kind kind;
  double epsilon;

  bool pointwise() const { return kind != Kind::None && kind != Kind::VanAlbada; }
};

struct Options {
  bool overset;
  unsigned solvePoints;
  Gradient gradient, reconstruction;
  FluxScheme scheme;
  RoeDissipation dissipation;
  bool lowMachCorrection, lowMachPreconditioner, slip, outputDissipation;
  double betaMax, desConstant, invTimeScale;
  bool ducros() const {
    return dissipation == RoeDissipation::FDDucros || dissipation == RoeDissipation::NTSDucros;
  }
  unsigned reconVars;  // extra pressure, and for non-SIMD schemes density and enthalpy
  double mach, mswAlpha, jst2, jst4, jstFix, jstStretch;
  unsigned points, edges, faces, monitors, steps, scalars, periodicPairs;
  int mpiComm, mpiRank;
  bool compactAmgx;  // Disable AmgX buffer over-allocation.
  unsigned char amgxAggregateSize;  // Aggregation target (2, 4 or 8), shared by flow and turbulence.
  bool residualPerVolume;  // Optional absolute FV residual statistics.
  bool checkLinearResidual;  // Re-evaluate b - A*dx after each native implicit solve.
  unsigned amgx;  // 0 native, 1 AmgX block Jacobi, 2 AmgX aggregation AMG
  bool amgxTurb;  // Use the same AmgX preconditioner for SA/SST transport.
  bool partitioned() const { return devices > 1 || amgx; }
  unsigned window;
  LuSgs luSgs;
  unsigned luSgsSweeps;  //!< Parallel Jacobi updates per triangular sweep.
  unsigned rasDomains;   //!< Logical one-ring subdomains per GPU partition.
  bool ilu, adaptive;
  unsigned historyLength;
  double adapt[6];
  /*--- Owned points, gradient stencil (one ring) and total points
   * (two rings when needed) coincide on a single device. ---*/
  unsigned nodes, stencil, devices, dualOrder;
  bool physicalStep;
  double physicalDt;
  bool viscous, sutherland, inc, sa, sst, sst2003, accurateTurb, muscl, periodic;
  bool turbReducer, musclTurb, limitCutoff;
  Limiter flowLimiter, turbLimiter;
  double musclKappa, turbKappa, venkatCoeff, distanceScale;
  bool wang() const { return flowLimiter.kind == Limiter::Kind::Wang || turbLimiter.kind == Limiter::Kind::Wang; }
  double mu, muRef, muTemperatureRef, muS, gas, pr, prt, betaFactor, scalarCfl, diffusion, maxTurb;
  double scalarInf[8], buffetK, buffetLambda, areaRef;
  double gamma, kappa, entropy, cfl, dtMax, maxUpdate, tolerance, epsilon;
  double rhoInf, pInf, velInf[3], forceRef, lengthRef;
  double cosAlpha, sinAlpha, cosBeta, sinBeta;
  bool fixedTurb;
  double fixedTurbDirection[3], fixedTurbThreshold;
};

struct CflStats {
  double minimum, maximum, sum;
};

struct Report {
  unsigned solvePoints;
  CflStats cfl;
  double volumeSquares[5];
  double rms[5], maximum[5], dtMin, dtMax, linearResidual;
  double cflLinearResidual;  //!< Solver estimate, independent of optional true residual reporting.
  unsigned location[5], linearSteps;
  int failed;
};

struct ScalarReport {
  double volumeSquares[8];
  double rms[8], maximum[8];
  unsigned location[8], linearSteps;
  double linearResidual, cflLinearResidual;
};

struct Loads {
  double force[3], moment[3], center[3], lift, drag, side, efficiency, thrust, torque, merit;
};

bool AmgxAvailable();

class DeviceEuler {
 public:
  virtual ~DeviceEuler() = default;
  virtual void Step(Report& report, Loads* loads, ScalarReport* extra, double* buffet, bool pastLimit) = 0;
  virtual void EndTimeStep() = 0;
  virtual void ScaleWallUnits(std::vector<double>& values) const = 0;
  virtual void Download(double* solution, double* residual, double* dt, double* scalar, double* scalarRes,
                        double* eddy, double* dissipation, double* cfl, double* flowTurb) const = 0;
};

std::unique_ptr<DeviceEuler> MakeEuler(unsigned dim, const Mesh& mesh, const Options& options, const double* solution);

}  // namespace su2gpu

class CEulerGPU {
  CSolver& flow;
  CSolver* aux = nullptr;
  bool inc, viscous, turb;
  CGeometry* geometry;
  CConfig* config;
  std::unique_ptr<su2gpu::DeviceEuler> device;
  std::vector<su2gpu::Loads> loads;
  std::vector<int> monitoring;
  std::vector<std::pair<unsigned short, unsigned long>> wallVertices;
  unsigned rowStart = 0;
  std::vector<double> dt, eddy, buffet, dissipation, cfl, flowTurb;

 public:
  CEulerGPU(CSolver** solvers, CGeometry* geometry, CConfig* config);
  void Step();
  void PrepareOutput(CSolver** solvers, bool final);
};
