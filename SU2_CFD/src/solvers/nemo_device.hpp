/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

#include <cstddef>
#include "../../include/output/CNEMOSurface.hpp"
#include "../../include/numerics/NEMO/NEMO_limiter_regularization.hpp"
#include <memory>
#include <vector>
#include "../../include/fluid/cuda/NEMOGas.hpp"

namespace su2gpu::nemo {

constexpr unsigned maxVar = maxSpecies + 3 + 2;
constexpr unsigned maxPrim = maxSpecies + 3 + 8;

struct Exterior {
  double prim[maxPrim], eve[maxSpecies], cons[maxVar];
};
struct Boundary {
  // Fixed states are indexed by marker. Walls and extrapolation need no ghost storage.
  enum : int { wall = -1, extrapolate = -2, outlet = -3, isothermal = -4, heat = -5, slip = -6 };
  double normal[3], correction[3];  // outward area vector and symmetry unit normal
  int exterior;
  double pressure, value, distance;
  unsigned neighbor;
  bool catalytic;
  unsigned char projection = 0;  // MG Euler-wall projection index, zero when inactive.
#ifdef __CUDACC__
  __device__ bool thermal() const { return exterior <= isothermal; }
  __device__ int constrained(int ns) const {
    // Preserve the reference BC_IsothermalNonCatalytic_Wall row numbering,
    // including the legacy 1..nDim rule for multi-species configurations.
    return exterior == isothermal ? 1 : exterior == heat ? (catalytic ? 1 : ns) : -1;
  }
#endif
};
struct Edge {
  unsigned left, right;
  double normal[3];
};
// Per-marker force and heat integrals. Use flat arrays on the device so
// that all components follow the same fixed reduction tree.
struct Load {
  static constexpr unsigned stride = 15, heat = 3 * stride, count = heat + 2;
  double data[count];
};
struct AnalysisPoint {
  size_t point;
  double normal[3];  // Inward, including the SU2 axisymmetric factor.
};
struct SurfacePoint {
  size_t point, boundary;
  double coord[3];
};
struct SurfacePatch {
  size_t begin, end;
  double origin[3];
  bool momentum, viscous;
};
struct SurfaceRange {
  size_t begin, end;
};
// Existing SU2 point halo plus a second plan for the two independent
// MUSCL fallback decisions on every edge crossing a partition.
struct Transfer {
  int peer;
  size_t offset, count;
};
struct HaloPlan {
  std::vector<unsigned> send, recv;
  std::vector<Transfer> sends, receives;
};
struct PeriodicPlan {
  HaloPlan nodes;
  std::vector<unsigned char> passive;
};
struct Distributed {
  int communicator = 0;
  bool active = false;
  HaloPlan nodes, sides;
  std::vector<PeriodicPlan> pairs;
  size_t periodicSize = 0;
};
struct Mesh {
  size_t owned = 0;
  Distributed mpi;
  std::vector<AnalysisPoint> analysisPoints;
  std::vector<SurfaceRange> analysisPatches, analysisRanges;
  std::vector<SurfacePoint> points;
  std::vector<SurfacePatch> patches;
  std::vector<SurfaceRange> ranges;
  std::vector<double> volume, coordinates, limiterDistance;
  std::vector<double> fullVolume, degree;
  std::vector<unsigned> periodicNodes;
  std::vector<int> periodicIndex;
  std::vector<unsigned char> periodicMask;
  std::vector<int> neighbors;  // signed edge IDs in native point-neighbor order
  std::vector<Edge> edges;
  std::vector<size_t> offsets;
  std::vector<int> incidence;  // signed, one-based edge index
  std::vector<size_t> boundaryOffsets;
  std::vector<Boundary> boundaries;
  std::vector<Exterior> exterior;
  std::vector<double> rk;
  // Optional topology provided by the same geometry routines as CSysMatrix.
  std::vector<size_t> fillOffsets;
  std::vector<unsigned> fillColumns, lineOffsets, linePoints;
  std::vector<int> lineEdges;
  std::vector<unsigned char> onLine;
  bool multigrid = false, smoothing = false;
  std::vector<size_t> childOffsets;
  std::vector<unsigned> children;
  const double *timeN = nullptr, *timeNm1 = nullptr;  // Initial physical history, copied on construction
};
enum class Gradient { First, GreenGauss, LeastSquares, Weighted };
enum class Slope { None, Venkat, VanAlbada, R3, R4, R5, Wang, Sharp, Wall };

enum class Flux { Ausm, PlusUp2, PlusM, Roe, Msw, Lax };
enum class Linear { FGMRES, Restarted, GCRODR, BiCGSTAB, CG, Smoother };
enum class Inner { None, BiCGSTAB, Smoother };
enum class Prec { Identity, LUSGS, Jacobi, ILU, Linelet };

struct NewtonOptions {
  bool enabled = false, assembled = false;
  unsigned startup = 0, innerSteps = 0, relaxFactor = 0;
  double startupDrop = 0., innerTol = 0., fullDrop = 0., epsilon = 0., relaxation = 1.;
};

struct Options {
  double dt;
  unsigned dim;
  bool frozen, limitVT;
  unsigned steps;  // zero selects explicit integration
  double tolerance, maxUpdate;
  double cfl, maxDt, kappa, eps2;
  Gradient gradient;
  Slope limiter;
  unsigned long limitIter;
  bool positivity;
  bool faceJac = false;
  bool adaptive = false, coarse = false, outputLimiter = false, regularizeLimiter = false;
  unsigned history = 0;
  unsigned long global = 0;
  double adapt[6]{}, unsteadyCfl = 0.;
  unsigned dualOrder = 0;
  bool classical = false;
  bool residualPerVolume = false;
  Linear linear = Linear::FGMRES;
  Inner inner = Inner::None;
  double omega = 1.;
  Prec prec = Prec::LUSGS;
  unsigned fill = 0;
  unsigned window = 0, deflation = 0;
  bool periodic = false;
  NewtonOptions newton{};
  Flux flux = Flux::Ausm;
  double limiterCoeff = 0., distanceScale = 0.;
  double mach = 0., mswAlpha = 0., lax = 0.;
  bool viscous = false, axisymmetric = false, superCatalytic = false, strict = false;
  Gradient viscGradient = Gradient::First;
  bool massFractionGradient = false;  // Physical species derivatives already represent grad(Y_s).
  int heavy = 0;
  double prandtl = 0., slipGasConstant = 0., catalyticEfficiency = 0., wallY[maxSpecies]{};
};
struct Stats {
  double squares[maxVar], volumeSquares[maxVar], maximum[maxVar];
  unsigned long index[maxVar];
  int invalid;
  unsigned iterations, relaxed, clipped, restored, equilibrated;
  double estimated, checked, minDt, maxDt, physicalDt, minCfl, maxCfl, sumCfl;
  unsigned long long fallback, reconstructed, limited, invalidSpecies;
};

class Device {
 public:
  virtual ~Device() = default;
  virtual void ShiftPhysicalTime() = 0;
  virtual Stats Step(unsigned long iteration, double ramp, bool initialTime, int rk, double cfl, bool startup) = 0;
  virtual void Restrict(Device& coarse, double factor, unsigned long iter, double ramp, double physicalDt) = 0;
  virtual double Prolong(Device& coarse, double damping, unsigned smooth, double coeff, bool startup, bool report) = 0;
  virtual void AdaptCoarseCfl(unsigned long iteration, double base, double scale) = 0;
  virtual Stats FinishCycle(unsigned long iteration, bool adapt) = 0;
  virtual void Analyze(double gasConstant, double gamma, bool massWeight, SurfaceIntegral* sums) const = 0;
  virtual void Monitor(double pressure, double factor, double length, Load* loads) const = 0;
  virtual void Download(double* u, double* v, double* residual, double* localDt, double* localCfl,
                        Transport* transport, double* grad, double* eve, double* limiter) const = 0;
};
std::unique_ptr<Device> CreateDevice(const Gas& gas, const Mesh& mesh, const double* state,
                                     const double* restartPrim, Options opts);

}  // namespace su2gpu::nemo
