/*!
 * \file CEulerGPU.cu
 * \brief Device-resident steady finite-volume flow iteration on an unstructured mesh.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "../../include/solvers/CEulerGPU.hpp"
#include "../drivers/device_mesh.hpp"
#include "../../include/numerics/flow/convection/ducros.hpp"
#include "su2_graph_partition.hpp"
#include "su2_overset_partition.hpp"
#include <math_constants.h>
#include <stdexcept>
#include "../../../Common/src/geometry/wall_types.hpp"
#include "../../../Common/src/geometry/wall_timing.cuh"
#include <algorithm>
#include <iostream>
#include <cstdlib>
#include <string>
#include <limits>
#include <type_traits>
#include "../../../Common/include/linear_algebra/GPUComms.cuh"

#ifdef SU2_CUDA_MPI
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#ifdef SU2_CUDA_AMGX
#include <amgx_c.h>
#include <sstream>
#endif
#ifdef SU2_CUDA_NCCL
#include <nccl.h>
#endif
#endif

namespace su2gpu {
template <int D>
struct State {
  double rho, vel[D], p, h, a;
};

template <int D>
__device__ inline double laminarViscosity(const Options& o, const State<D>& s) {
  if (!o.sutherland) return o.mu;
  const double temperature = s.p / (o.gas * s.rho);
  const double ratio = temperature / o.muTemperatureRef;
  return o.muRef * ratio * sqrt(ratio) * (o.muTemperatureRef + o.muS) / (temperature + o.muS);
}
}  // namespace su2gpu

#include "su2_roe.cuh"
#include "su2_bc.cuh"
#include "su2_rotation.cuh"
#include "su2_krylov.cuh"
#include "su2_loads.cuh"
#include "su2_report.cuh"

namespace su2gpu {
namespace {

constexpr unsigned threads = 128;
constexpr unsigned blocks(unsigned n) { return (n + threads - 1ul) / threads; }

#include "su2_adaptive_cfl.cuh"

template <int D>
struct View {
  const unsigned char* overset;
  const MixsurWeight* mixsur;
  double* remoteDonors;
  double *localCfl, *relax;
  CflHistory* adapt;
  const Edge* edges;
  const Face* faces;
  const unsigned *row, *boundary;
  const int* incident;
  const unsigned char *periodicNode, *physical;
  double *recon, *sensor, *sensorDenominator, *lambda, *laplacian, *neighbors;
  double *dissipation, *ducros, *maxLength;
  const double *volume, *fullVolume;
  double* flowTurb;
  State<D> *state, *far;
  double *beta, *coord, *grad, *viscRadius, *traction, *buffet, *rawResidual;
  double *distance, *sharp, *ranges, *scalar, *scalarRes, *eddy, *blend, *limiter;
  unsigned char *firstOrder, *pastLimit;
  ScalarReport* stats;
  unsigned char* afterFirst;
  double* localZ;
  double *prev, *older, *prevTurb, *olderTurb;
  double *solution, *residual, *rawDt, *dt, *radius, *flux;
  double *left, *right, *diagonal, *inverse, *increment;
  KrylovData* krylov;
  Report* report;
};

#include "su2_transport.cuh"
#include "su2_least_squares.cuh"
#include "su2_low_mach.cuh"
#include "su2_reconstruction.cuh"
#include "su2_ausm.cuh"
#include "su2_hllc.cuh"
#include "su2_sw.cuh"
#include "su2_jst.cuh"

template <int D>
__global__ void wallStress(Options o, View<D> v) {
  const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= o.faces || v.faces[j].monitor < 0 || !v.faces[j].noSlip) return;
  const auto& face = v.faces[j];
  const double* g = v.grad + size_t(face.node) * (D + 1 + o.scalars + o.reconVars) * D;
  double* force = v.traction + j * D;
  stress<D>(g, face.normal, laminarViscosity(o, v.state[face.node]) / o.forceRef, force);
  double area2 = 0, normal = 0, speed2 = 0, shear2 = 0, dot = 0;
  for (int d = 0; d < D; ++d) {
    area2 += face.normal[d] * face.normal[d];
    normal += face.normal[d] * force[d];
    speed2 += o.velInf[d] * o.velInf[d];
  }
  if (!(area2 > 0)) return;
  for (int d = 0; d < D; ++d) {
    const double shear = force[d] - face.normal[d] * normal / area2;
    shear2 += shear * shear;
    dot += shear * o.velInf[d];
  }
  const double alignment = shear2 > 0 ? dot / sqrt(shear2 * speed2) : 0.0;
  const double sensor = sqrt(area2) / (o.areaRef * (1 + exp(2 * o.buffetK * (alignment + o.buffetLambda))));
  atomicAdd(v.buffet + face.monitor, sensor);
  atomicAdd(v.buffet + o.monitors, sensor);
}

template <int D>
__device__ void primitive(const double* u, Options o, State<D>& s, Report* report, double tke) {
  if (o.inc) {
    s.rho = o.rhoInf;
    s.p = u[0];
    for (int d = 0; d < D; ++d) s.vel[d] = u[1 + d];
    s.h = s.a = 0;
    if (!isfinite(s.p)) atomicExch(&report->failed, 1);
    return;
  }
  const double gamma = o.gamma;
  s.rho = u[0];
  double speed2 = 0.0;
  for (int d = 0; d < D; ++d) {
    s.vel[d] = u[d + 1] / s.rho;
    speed2 += s.vel[d] * s.vel[d];
  }
  // Follow CIdealGas::SetTDState_rhoe. Roundoff in nearly uniform pressure
  // and enthalpy can be amplified by limiters using machine epsilon.
  const double energy = u[D + 1] / s.rho - (0.5 * speed2 + tke);
  s.p = ((gamma - 1.0) * s.rho) * energy;
  s.h = (u[D + 1] + s.p) / s.rho;
  s.a = sqrt(gamma * s.p / s.rho);
  if (!(s.rho > 0 && s.p > 0 && isfinite(s.a) && isfinite(s.h))) atomicExch(&report->failed, 1);
}

template <int D>
__global__ void initializeUniform(Options o, View<D> v, InitialState initial) {
  constexpr int N = D + 2;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.nodes) return;
  for (int k = 0; k < N; ++k) v.solution[i * N + k] = initial.flow[k];
  for (unsigned k = 0; k < o.scalars; ++k) v.scalar[i * o.scalars + k] = initial.scalar[k];
}

template <int D>
__global__ void initialize(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < o.nodes) primitive(v.solution + i * (D + 2), o, v.state[i], v.report, o.sst ? v.scalar[2 * i] : 0);
}

/*--- Use the same numerical flux on interior and open boundary faces.
 * The boundary exterior state is fixed, so only the left block is needed. ---*/
template <FluxScheme S, bool Interior, int D>
__device__ inline void upwind(State<D> a, State<D> b, const double* normal, const Options& o, bool fallback,
                              double si, double sj, double* flux, double* left, double* right, double weight = 1.0) {
  if constexpr (S == FluxScheme::Roe) {
    const double entropy = fallback && !o.lowMachCorrection ? fmax(1.0, o.entropy) : o.entropy;
    roe(a, b, normal, o.gamma, o.kappa, entropy, flux, weight);
    if (left) roeJacobian(a, b, normal, o.gamma, o.kappa, entropy, left, right, weight, o.lowMachCorrection);
  } else {
    double area2 = 0.0;
    for (int d = 0; d < D; ++d) area2 += normal[d] * normal[d];
    if (area2 == 0.0) {
      for (int k = 0; k < D + 2; ++k) flux[k] = 0.0;
      for (int k = 0; k < (D + 2) * (D + 2); ++k) {
        if (left) left[k] = 0.0;
        if (right) right[k] = 0.0;
      }
      return;
    }
    if constexpr (S == FluxScheme::Hllc || S == FluxScheme::Ausm) {
      auto soundSpeed = [&](const State<D>& state) {
        double h = state.h;
        for (int d = 0; d < D; ++d) h -= 0.5 * state.vel[d] * state.vel[d];
        if constexpr (S == FluxScheme::Ausm) h = o.gamma * (h - state.p / state.rho);
        return sqrt(fabs((o.gamma - 1.0) * h));
      };
      a.a = soundSpeed(a);
      b.a = soundSpeed(b);
    }
    if constexpr (S == FluxScheme::Hllc)
      hllc(a, b, normal, o, flux, left, right);
    else if constexpr (S == FluxScheme::Ausm || S == FluxScheme::AusmUp)
      ausm<D, S == FluxScheme::AusmUp>(a, b, normal, o, flux, left, right);
    else
      swFlux<D, S == FluxScheme::Msw, Interior>(a, b, normal, o, si, sj, fallback, flux, left, right);
  }
}

template <int D, bool Implicit, FluxScheme S>
__global__ void evaluateEdges(Options o, View<D> v) {
  constexpr int N = D + 2;
  const size_t e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= o.edges) return;
  const auto& edge = v.edges[e];
  const auto& l = v.state[edge.left];
  const auto& r = v.state[edge.right];
  if (o.inc) {
    v.radius[e] = fds(l, r, edge.normal, *v.beta, v.flux + e * N);
    return;
  }
  v.radius[e] = spectralRadius(l, r, edge.normal);
  double *left = nullptr, *right = nullptr;
  if constexpr (Implicit) {
    left = v.left + e * N * N;
    right = v.right + e * N * N;
  }
  if constexpr (S == FluxScheme::Jst || S == FluxScheme::JstKe) {
    jst<D, S == FluxScheme::JstKe>(o, v, edge.left, edge.right, edge.normal, v.flux + e * N, left, right);
  } else {
    auto a = l, b = r;
    const bool fallback = o.muscl && !reconstruct(o, v, e, a, b);
    const double si = S == FluxScheme::Msw ? v.sensor[edge.left] : 0.0;
    const double sj = S == FluxScheme::Msw ? v.sensor[edge.right] : 0.0;
    const double weight = S == FluxScheme::Roe ? roeWeight(o, v, edge) : 1.0;
    upwind<S, true>(a, b, edge.normal, o, fallback, si, sj, v.flux + e * N, left, right, weight);
  }
  if (o.viscous) {
    viscousFlux(o, v, edge.left, edge.right, r, edge.normal, v.flux + e * N, left, right);
    v.viscRadius[e] = diffusionRadius(o, v, edge.left, edge.right, edge.normal);
  }
}

/*--- Small dense block Jacobi factors. Each thread owns one diagonal block. ---*/
template <int N>
__device__ void invert(double* a, double* inv, Report* report) {
  for (int j = 0; j < N * N; ++j) inv[j] = j % (N + 1) == 0 ? 1.0 : 0.0;
  for (int k = 0; k < N; ++k) {
    int p = k;
    for (int i = k + 1; i < N; ++i)
      if (fabs(a[i * N + k]) > fabs(a[p * N + k])) p = i;
    const double pivot = a[p * N + k];
    if (pivot == 0.0 || !isfinite(pivot)) {
      atomicExch(&report->failed, 1);
      return;
    }
    for (int j = 0; j < N; ++j) {
      const double x = a[p * N + j], y = inv[p * N + j];
      a[p * N + j] = a[k * N + j];
      inv[p * N + j] = inv[k * N + j];
      a[k * N + j] = x / pivot;
      inv[k * N + j] = y / pivot;
    }
    for (int i = 0; i < N; ++i) {
      if (i == k) continue;
      const double x = a[i * N + k];
      for (int j = 0; j < N; ++j) {
        a[i * N + j] -= x * a[k * N + j];
        inv[i * N + j] -= x * inv[k * N + j];
      }
    }
  }
}

/*--- CPU BC_Sym_Plane follows strong walls and periodic row assembly.
 * Project both the momentum residual and the corresponding Jacobian rows. ---*/
template <int D, bool Implicit>
__device__ inline void projectSlip(const View<D>& v, size_t i, double* residual, double* diagonal) {
  constexpr int N = D + 2;
  for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
    const auto& face = v.faces[j];
    if (face.kind != Boundary::Slip) continue;
    projectWall<D>(face.unit, residual);
    if constexpr (Implicit) {
      for (int k = 0; k < N; ++k) {
        double normal = 0;
        for (int d = 0; d < D; ++d) normal += face.unit[d] * diagonal[(d + 1) * N + k];
        for (int d = 0; d < D; ++d) diagonal[(d + 1) * N + k] -= face.unit[d] * normal;
      }
    }
  }
}

/*--- Overset constraints act on increments. Keep the full matrix layout and
 * replace the receiving row by I, leaving the neighboring solve row intact.
 * The flow edge blocks are shared, so their row masks are applied on read. ---*/
template <int K, int D>
__device__ inline void freezeOversetRow(const View<D>& v, size_t i, double* rhs, bool implicit) {
  for (int k = 0; k < K; ++k) rhs[i * K + k] = 0.0;
  if (!implicit) return;
  for (int k = 0; k < K; ++k) v.increment[i * K + k] = 0.0;
  for (int b = 0; b < K * K; ++b) {
    const double value = b % (K + 1) == 0 ? 1.0 : 0.0;
    v.diagonal[i * K * K + b] = value;
    v.inverse[i * K * K + b] = value;
  }
}

/*--- Gather one row in mesh order without edge atomics. Each edge stores the
 * derivatives with respect to its two states. The other row has opposite sign. ---*/
template <int D, bool Implicit, FluxScheme S>
__global__ void assemble(Options o, View<D> v) {
  constexpr int N = D + 2, B = N * N;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  double sum[N]{}, diagonal[B]{}, radius = 0.0, diff = 0.0;
  for (unsigned j = v.row[i]; j < v.row[i + 1]; ++j) {
    const int idx = v.incident[j];
    const size_t e = abs(idx) - 1;
    const double sign = idx > 0 ? 1.0 : -1.0;
    radius += v.radius[e];
    if (o.viscous) diff += v.viscRadius[e];
    for (int k = 0; k < N; ++k) sum[k] += sign * v.flux[e * N + k];
    if constexpr (Implicit) {
      const double* block = (idx > 0 ? v.left : v.right) + e * B;
      for (int k = 0; k < B; ++k) diagonal[k] += sign * block[k];
    }
  }
  if (o.dualOrder) {
    const double scale = v.volume[i] / o.physicalDt;
    for (int k = 0; k < N; ++k) {
      const size_t a = i * N + k;
      sum[k] += scale * (o.dualOrder == 1 ? v.solution[a] - v.prev[a] :
                         0.5 * (3 * v.solution[a] - 4 * v.prev[a] + v.older[a]));
      if constexpr (Implicit) diagonal[k * N + k] += scale * (o.dualOrder == 1 ? 1 : 1.5);
    }
  }
  const auto start = v.boundary[i], end = v.boundary[i + 1];
  for (unsigned j = start; j < end; ++j) {
    const auto& face = v.faces[j];
    if (face.kind == Boundary::Periodic || face.kind == Boundary::Slip) continue;
    if (o.viscous) diff += diffusionRadius(o, v, i, i, face.normal);
    // The artificial face closes the gradient and time-step stencil only.
    if (face.noSlip || face.kind == Boundary::Overset)
      radius += spectralRadius(v.state[i], v.state[i], face.normal);
    if (face.wall || face.kind == Boundary::Overset) continue;
    State<D> exterior{};
    exterior.rho = o.rhoInf;
    exterior.p = o.pInf;
    for (int d = 0; d < D; ++d) exterior.vel[d] = o.velInf[d];
    double flux[N], jac[B];
    if (o.inc) {
      double n[D], speed = 0, area2 = 0;
      for (int d = 0; d < D; ++d) {
        n[d] = -face.normal[d];
        area2 += n[d] * n[d];
        speed += v.state[i].vel[d] * n[d];
      }
      radius += fabs(speed) + *v.beta * sqrt(area2);
      fds(v.state[i], exterior, n, *v.beta, flux);
    } else {
      radius += spectralRadius(v.state[i], v.state[i], face.normal);
      State<D> far = exterior;
      double n[D];
      for (int d = 0; d < D; ++d) n[d] = -face.normal[d];
      far = face.kind == Boundary::Far
                ? farState(v.state[i], exterior, face.normal, o.gamma, o.sst ? o.scalarInf[0] : 0.0)
                : openState(o, face, v.state[i], v.report);
      upwind<S, false>(v.state[i], far, n, o, false, 0.0, 0.0, flux, Implicit ? jac : nullptr, nullptr);
      if (o.scalars) v.far[j] = far;
      if (o.viscous && (face.kind == Boundary::Far || face.kind == Boundary::SupersonicOutlet)) {
        viscousFlux(o, v, i, i, far, n, flux, Implicit ? jac : nullptr, nullptr, face.spacing,
                    face.kind == Boundary::SupersonicOutlet);
      }
    }
    for (int k = 0; k < N; ++k) sum[k] += flux[k];
    if constexpr (Implicit)
      for (int k = 0; k < B; ++k) diagonal[k] += jac[k];
  }
  for (unsigned j = start; j < end; ++j) {
    const auto& face = v.faces[j];
    if (face.noSlip) {
      thermalWall(o, face, v.state, v.eddy, sum[N - 1], Implicit ? diagonal + N * (N - 1) : nullptr);
      for (int d = 1; d <= D; ++d) {
        sum[d] = 0;
        if constexpr (Implicit)
          for (int k = 0; k < N; ++k) diagonal[d * N + k] = (k == d);
      }
    }
  }
  if (o.slip && !o.periodic) projectSlip<D, Implicit>(v, i, sum, diagonal);
  if (o.inc) {
    /*--- SU2 writes the unpreconditioned residual to the volume file, but
     * uses the preconditioned residual for history and the explicit step. ---*/
    for (int k = 0; k < N; ++k) v.rawResidual[i * N + k] = sum[k];
    for (int d = 0; d < D; ++d) sum[d + 1] = (sum[d + 1] - v.state[i].vel[d] * sum[0]) / o.rhoInf;
    sum[0] *= *v.beta * *v.beta;
  }
  for (int k = 0; k < N; ++k) v.residual[i * N + k] = Implicit ? -sum[k] : sum[k];
  const double cfl = o.adaptive ? v.localCfl[i] : o.cfl;
  double raw = cfl * v.volume[i] / radius;
  if (diff > 0) raw = fmin(raw, 0.25 * cfl * v.volume[i] * v.volume[i] / diff);
  v.rawDt[i] = raw;
  v.dt[i] = o.physicalStep ? o.physicalDt : fmin(raw, o.dtMax);
  if (o.dualOrder && !Implicit) v.dt[i] = fmin(v.dt[i], (2.0 / 3) * o.physicalDt);
  if (v.overset && v.overset[i]) {
    freezeOversetRow<N>(v, i, v.residual, Implicit);
    return;
  }
  if constexpr (Implicit) {
    if (o.periodic) {
      for (int k = 0; k < B; ++k) v.diagonal[i * B + k] = diagonal[k];
      return;  // Add the pseudo-time term only after combining periodic rows.
    }
    addPseudoTime(o, v.state[i], v.volume[i] / v.dt[i], diagonal);
    for (int k = 0; k < B; ++k) v.diagonal[i * B + k] = diagonal[k];
    invert<N>(diagonal, v.inverse + i * B, v.report);
  }
}

/*--- A pair is visited once per partition, from the smaller local index.
 * Remote donors occupy ghost slots. As in SU2, the explicit scheme advances
 * both sides, whereas the implicit scheme solves the active side only. ---*/
template <int D, bool Implicit>
__global__ void completePeriodic(Options o, View<D> v, unsigned pair) {
  constexpr int N = D + 2, B = N * N;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
    const auto& face = v.faces[j];
    if (face.kind != Boundary::Periodic || face.pair != pair || face.neighbor <= i) continue;
    const size_t a = face.passive ? face.neighbor : i, b = face.passive ? i : face.neighbor;
    v.dt[a] = v.dt[b] = fmin(v.dt[a], v.dt[b]);
    if (face.rotating) {
      const double* toMaster = face.passive ? face.rotation : face.donorRotation;
      const double* toPassive = face.passive ? face.donorRotation : face.rotation;
      double donated[N], total[N];
      rotatePeriodicConservative<D>(toMaster, v.residual + b * N, donated);
      for (int k = 0; k < N; ++k) total[k] = v.residual[a * N + k] + donated[k];
      if constexpr (!Implicit) rotatePeriodicConservative<D>(toPassive, v.residual + a * N, donated);
      for (int k = 0; k < N; ++k) v.residual[a * N + k] = total[k];
      if constexpr (Implicit) {
        for (int k = 0; k < N; ++k) v.residual[b * N + k] = 0;
      } else {
        for (int k = 0; k < N; ++k) v.residual[b * N + k] += donated[k];
      }
    } else {
      for (int k = 0; k < N; ++k) {
        v.residual[a * N + k] += v.residual[b * N + k];
        v.residual[b * N + k] = Implicit ? 0 : v.residual[a * N + k];
      }
    }
    if constexpr (Implicit) {
      if (face.rotating) {
        const double* toMaster = face.passive ? face.rotation : face.donorRotation;
        double donated[B];
        rotatePeriodicJacobian<D>(toMaster, v.diagonal + b * B, donated);
        for (int k = 0; k < B; ++k) v.diagonal[a * B + k] += donated[k];
      } else {
        for (int k = 0; k < B; ++k) v.diagonal[a * B + k] += v.diagonal[b * B + k];
      }
      for (int k = 0; k < B; ++k) v.diagonal[b * B + k] = k % (N + 1) == 0;
    }
  }
}

template <int D, bool Implicit>
__global__ void projectPeriodicWalls(Options o, View<D> v) {
  constexpr int N = D + 2, B = N * N;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  const double volume = v.fullVolume[i];
  if (o.slip) projectSlip<D, Implicit>(v, i, v.residual + i * N, Implicit ? v.diagonal + i * B : nullptr);
  if constexpr (Implicit) {
    double* block = v.diagonal + i * B;
    addPseudoTime(o, v.state[i], volume / v.dt[i], block);
    double work[B];
    for (int k = 0; k < B; ++k) work[k] = block[k];
    invert<N>(work, v.inverse + i * B, v.report);
  }
}

template <int D>
__global__ void copyPeriodicState(Options o, View<D> v, unsigned pair) {
  const size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= o.faces || v.faces[j].pair != pair || !v.faces[j].passive || v.faces[j].node >= o.points) return;
  const auto& face = v.faces[j];
  double* u = v.solution + size_t(face.node) * (D + 2);
  const double* donor = v.solution + size_t(face.neighbor) * (D + 2);
  if (face.rotating)
    rotatePeriodicConservative<D>(face.donorRotation, donor, u);
  else
    for (int k = 0; k < D + 2; ++k) u[k] = donor[k];
  primitive(u, o, v.state[face.node], v.report, o.sst ? v.scalar[2 * face.node] : 0.0);
}

template <int N>
__device__ void multiplyAdd(const double* block, const double* x, double sign, double* y) {
  for (int r = 0; r < N; ++r) {
    double sum = 0;
    for (int c = 0; c < N; ++c) sum += block[r * N + c] * x[c];
    y[r] += sign * sum;
  }
}

#include "su2_turbulence.cuh"

// Match CGeometry::NearestNeighborDistance. Each owned wall vertex has
// complete edge rows and boundary flags for its first-ring neighbors.
template <int D>
__global__ void initializeWallSpacing(Options o, View<D> v, Face* faces) {
  const unsigned a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= o.faces || !faces[a].noSlip || faces[a].node >= o.points) return;
  const unsigned i = faces[a].node;
  double spacing = CUDART_INF;
  for (unsigned k = v.row[i]; k < v.row[i + 1]; ++k) {
    const int id = v.incident[k];
    const auto& edge = v.edges[abs(id) - 1];
    const unsigned j = id > 0 ? edge.right : edge.left;
    const double d = v.distance[j];
    if (d <= o.epsilon || d >= spacing) continue;
    bool wall = false;
    for (unsigned b = v.boundary[j]; b < v.boundary[j + 1]; ++b) wall |= faces[b].noSlip;
    if (!wall) spacing = d;
  }
  if (spacing == CUDART_INF) {
    double normal[D]{};
    for (unsigned b = v.boundary[i]; b < v.boundary[i + 1]; ++b) {
      if (faces[b].noSlip)
        for (int d = 0; d < D; ++d) normal[d] += faces[b].normal[d];
    }
    double norm2 = 0;
    for (int d = 0; d < D; ++d) norm2 += normal[d] * normal[d];
    spacing = 2 * v.fullVolume[i] / sqrt(norm2);
  }
  faces[a].spacing = spacing;
}

__global__ void scaleWallUnits(const Face* faces, unsigned count, unsigned owned, double* units) {
  const unsigned a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a < count && faces[a].noSlip && faces[a].node < owned)
    units[faces[a].wallIndex] *= faces[a].spacing;
}

#include "su2_periodic.cuh"
#include "su2_ilu.cuh"
#include "su2_lusgs.cuh"
#include "su2_lusgs_line.cuh"
#include "su2_lusgs_jacobi.cuh"
#include "su2_lusgs_ras.cuh"

template <int N, int D>
__global__ void precondition(unsigned points, View<D> v, const double* x, double* z) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= points || v.krylov->done) return;
  double result[N]{};
  multiplyAdd<N>(v.inverse + i * N * N, x + i * N, 1.0, result);
  for (int k = 0; k < N; ++k) z[i * N + k] = result[k];
}

template <int D>
__global__ void applyMatrix(unsigned points, View<D> v, const double* x, double* y, const unsigned* rows = nullptr) {
  constexpr int N = D + 2;
  const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= points || v.krylov->done) return;
  const size_t i = rows ? rows[row] : row;
  if (v.overset && v.overset[i]) {
    for (int k = 0; k < N; ++k) y[i * N + k] = x[i * N + k];
    return;
  }
  double result[N]{};
  for (unsigned j = v.row[i]; j < v.row[i + 1]; ++j) {
    const int idx = v.incident[j];
    const size_t e = abs(idx) - 1;
    const size_t neighbor = idx > 0 ? v.edges[e].right : v.edges[e].left;
    const double* block = (idx > 0 ? v.right : v.left) + e * N * N;
    multiplyAdd<N>(block, x + neighbor * N, idx > 0 ? 1.0 : -1.0, result);
  }
  /*--- Project the sum of off-diagonal products. Modifying the edge blocks
   * themselves would also change the neighboring row. ---*/
  for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
    if (v.faces[j].passive) {
      for (int k = 0; k < N; ++k) result[k] = 0;
    } else if (v.faces[j].noSlip) {
      for (int d = 1; d <= D; ++d) result[d] = 0;
    } else if (v.faces[j].wall) projectWall<D>(v.faces[j].unit, result);
  }
  multiplyAdd<N>(v.diagonal + i * N * N, x + i * N, 1.0, result);
  for (int k = 0; k < N; ++k) y[i * N + k] = result[k];
}

#include "su2_flow_rows.cuh"

template <int D>
void multiplyFlow(unsigned count, View<D> v, const double* x, double* y, cudaStream_t stream,
                  const unsigned* rows = nullptr, flow_rows::Index index = {}) {
  if constexpr (D == 3)
    flow_rows::launch<flow_rows::Operation::Multiply>(v, index, rows, 0, count, count, x, y, stream);
  else
    applyMatrix<<<blocks(count), threads, 0, stream>>>(count, v, x, y, rows);
}

template <int D, bool Implicit>
__global__ void advance(Options o, View<D> v) {
  constexpr int N = D + 2;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  if (v.overset && v.overset[i]) {
    if (o.adaptive) v.relax[i] = 1.0;
    return;
  }
  double* u = v.solution + i * N;
  const double* du = (Implicit ? v.increment : v.residual) + i * N;
  double factor;
  if constexpr (Implicit) {
    const double rho = fmax(u[0], o.epsilon), nextRho = fmax(rho + du[0], o.epsilon);
    double e = u[N - 1], nextE = e + du[N - 1];
    for (int k = 1; k <= D; ++k) {
      e -= 0.5 * u[k] * u[k] / rho;
      nextE -= 0.5 * (u[k] + du[k]) * (u[k] + du[k]) / nextRho;
    }
    const double ratio = fmax(fabs(du[0]) / rho, fabs(nextE - e) / fmax(e, o.epsilon));
    factor = fmin(1.0, o.maxUpdate / fmax(ratio, o.epsilon));
    if (factor < 1e-10) factor = 0.0;
  } else {
    const double volume = v.fullVolume[i];
    factor = -v.dt[i] / volume;
  }
  for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
    if (v.faces[j].noSlip) {
      for (int d = 0; d < D; ++d) u[d + 1] = 0;
    } else if (v.faces[j].wall) {
      projectWall<D>(v.faces[j].unit, u);
    }
  }
  if (o.adaptive) v.relax[i] = Implicit ? factor : 1.0;
  for (int k = 0; k < N; ++k) u[k] += factor * du[k];
  primitive(u, o, v.state[i], v.report, o.sst ? v.scalar[2 * i] : 0);
}

#include "su2_overset.cuh"

template <int D> class PartitionedEuler;
class MpiTransport;

template <int D>
class ResidentEuler final : public DeviceEuler {
  friend class PartitionedEuler<D>;
  friend class MpiTransport;
  static constexpr int N = D + 2;
  Options o;
  View<D> v{};
  OversetView overset;
  std::vector<double> probeExpected;
  void setupOverset(const OversetPlan& plan) {
    v.overset = upload(plan.kind);
    v.remoteDonors = allocate<double>(size_t(plan.remote) * N);
    overset.count = plan.receivers.size();
    overset.receiver = upload(plan.receivers);
    overset.offset = upload(plan.offsets);
    overset.source = upload(plan.sources);
    overset.weight = upload(plan.weights);
    overset.pending = allocate<double>(size_t(overset.count) * N);
    std::vector<unsigned> local, remote;
    for (unsigned r = 0; r < overset.count; ++r) {
      bool external = false;
      for (unsigned a = plan.offsets[r]; a < plan.offsets[r+1]; ++a) external |= plan.sources[a] >= o.points;
      (external ? remote : local).push_back(r);
    }
    overset.local = local.size();
    local.insert(local.end(), remote.begin(), remote.end());
    overset.rows = upload(local);
    if (!plan.probe.empty()) {
      // Before the first solve the unused residual vector can host a
      // full-width nonuniform probe. Neither initial state is modified.
      gpuErrChk(cudaMemcpy(v.residual, plan.probe.data(), plan.probe.size()*sizeof(double), cudaMemcpyHostToDevice));
      probeExpected = plan.expected;
    }
  }

  template <int K>
  void projectLocal() {
    if (overset.local)
      interpolateOverset<K><<<blocks(overset.local), threads, 0, stream>>>(o, v, overset, 0, overset.local);
  }

  template <int K>
  void projectFinish(bool probe = false) {
    const unsigned n = overset.count - overset.local;
    if (n) interpolateOverset<K><<<blocks(n), threads, 0, stream>>>(o, v, overset, overset.local, overset.count);
    if (overset.count)
      commitOverset<K><<<blocks(overset.count), threads, 0, stream>>>(o, v, overset, probe);
  }

  double checkOversetProbe() {
    std::vector<double> actual(probeExpected.size());
    gpuErrChk(cudaMemcpyAsync(actual.data(), v.solution, actual.size()*sizeof(double), cudaMemcpyDeviceToHost, stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    std::swap(v.solution, v.residual);
    double error = 0.0;
    for (size_t k = 0; k < actual.size(); ++k) {
      const double delta = std::abs(actual[k] - probeExpected[k]);
      error = std::isfinite(delta) ? std::max(error, delta) : std::numeric_limits<double>::infinity();
    }
    std::vector<double>().swap(probeExpected);
    return error;
  }

  static void reportOversetProbe(double error) {
    std::cout << "CUDA OVERSET_DCI_VERIFY " << (error <= 1.e-12 ? "PASS" : "FAIL")
              << " max_error=" << error << std::endl;
    if (!(error <= 1.e-12)) throw std::runtime_error("CUDA overset projection differs from CPU.");
  }
  double *mainFactors = nullptr, *reconFactors = nullptr, *rangeScratch = nullptr;
  std::vector<void*> allocations;
  double *basis = nullptr, *directions = nullptr, *hessenberg = nullptr;
  Partial* partial;
  CflStats* cflPartial = nullptr;
  Loads* loads;
  size_t loadCount;
  cudaStream_t stream{};
  cudaGraphExec_t stepGraph{};

  template <class T>
  T* allocate(size_t n, const T* source = nullptr) {
    if (!n) return nullptr;
    T* ptr;
    gpuErrChk(cudaMalloc(&ptr, n * sizeof(T)));
    allocations.push_back(ptr);
    if (source) {
      gpuErrChk(cudaMemcpy(ptr, source, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    return ptr;
  }

  template <class T>
  T* upload(const std::vector<T>& data) {
    return allocate(data.size(), data.data());
  }

  double* setupGeometry(Gradient method) {
    if (method == Gradient::GreenGauss) return nullptr;
    auto* factors = allocate<double>(size_t(o.stencil) * (D * (D + 1) / 2));
    leastSquares<D, true><<<blocks(o.stencil), threads, 0, stream>>>(
        o, v, method == Gradient::Weighted, factors, nullptr, 1);
    return factors;
  }

  void refreshGradients(bool beforeSST = false) {
    // CNSSolver::Preprocessing(Output=true) refreshes temperature and velocity only.
    // Keep the flow sweep's density gradient for conservative SST reconstruction.
    const int active = D + 1 + o.scalars + (beforeSST ? 0 : o.reconVars);
    const auto grid = blocks(o.stencil);
    auto compute = [&](Gradient method, double* factors, double* result) {
      auto fields = v;
      fields.grad = result;
      if (method == Gradient::GreenGauss) {
        gradients<<<grid, threads, 0, stream>>>(o, fields, active);
      } else {
        leastSquares<D, false><<<grid, threads, 0, stream>>>(o, fields, method == Gradient::Weighted, factors, result, active);
      }
      // Green-Gauss projects each partial wall gradient before summation.
      // Least squares solves the combined stencil first, then projects.
      if (o.slip && o.faces) correctWallGradients<<<grid, threads, 0, stream>>>(o, fields, active);
      if (o.periodic && method == Gradient::GreenGauss)
        for (unsigned pair = 0; pair < o.periodicPairs; ++pair)
          completePeriodicGradients<<<grid, threads, 0, stream>>>(o, fields, active, pair);
    };
    compute(o.gradient, mainFactors, v.grad);
    if (v.recon != v.grad) compute(o.reconstruction, reconFactors, v.recon);
  }

  unsigned fieldCount() const { return D + 1 + o.scalars + o.reconVars; }
  unsigned rangeBlocks() const { return std::min(512u, blocks(o.points)); }

  void localRanges() {
    const auto n = rangeBlocks();
    limiterRanges<false><<<dim3(n, fieldCount()), threads, 0, stream>>>(o, v, o.points, rangeScratch);
    limiterRanges<true><<<dim3(1, fieldCount()), threads, 0, stream>>>(o, v, n, rangeScratch);
  }

  void prepareDissipation() {
    roeSensors<false><<<blocks(o.stencil), threads, 0, stream>>>(o, v);
    if (o.ducros()) ducrosMaximum<<<blocks(o.points), threads, 0, stream>>>(o, v);
  }

  void resetAdaptation() {
    gpuErrChk(cudaMemsetAsync(v.adapt, 0, sizeof(CflHistory), stream));
    resetCfl<<<blocks(o.points), threads, 0, stream>>>(o, v.localCfl);
  }

  void updateCfl() {
    const unsigned n = rangeBlocks();
    adaptCfl<false><<<n, threads, 0, stream>>>(o, v.adapt, v.relax, v.localCfl, o.points, cflPartial, v.report);
    adaptCfl<true><<<1, threads, 0, stream>>>(o, v.adapt, v.relax, v.localCfl, n, cflPartial, v.report);
  }

  void launchStep(bool pastLimit) {
    if (v.pastLimit) gpuErrChk(cudaMemsetAsync(v.pastLimit, pastLimit, 1, stream));
    gpuErrChk(cudaGraphLaunch(stepGraph, stream));
  }

  template <bool Turb>
  void limit() {
    const auto grid = blocks(o.stencil);
    limitSlopes<D, Turb><<<grid, threads, 0, stream>>>(o, v);
    if (o.periodic && o.faces)
      for (unsigned pair = 0; pair < o.periodicPairs; ++pair)
        matchLimiters<D, Turb><<<blocks(o.faces), threads, 0, stream>>>(o, v, pair);
  }

  IluView ilu{};
  LuSgsColorView luSgsColor{};
  LuSgsRasView luSgsRas{};
  LuSgsLineView luSgsLine{};
  std::vector<std::vector<unsigned>> rasColors;
  std::vector<unsigned> rasOffsets, rasCoreOffsets;
  double *luSgsForward = nullptr, *luSgsWork = nullptr;
  LuSgsLevelView luSgsLevel{};
  flow_rows::Index flowIndex{};
  std::vector<unsigned> colors, forwardLevels, backwardLevels;

  /// Upload the shared owned-row permutation and return the number of local off-diagonal blocks.
  template <class PatternView>
  size_t setupColors(const Mesh& mesh, PatternView& target) {
    IluPattern pattern(mesh, o.points);
    colors = std::move(pattern.offsets);
    target.order = upload(pattern.order);
    target.row = upload(pattern.row);
    target.split = upload(pattern.split);
    target.entry = upload(pattern.entry);
    return pattern.entry.size();
  }

  template <int K>
  void buildILU() {
    for (size_t c = 1; c < colors.size(); ++c)
      factorILU<K><<<blocks(colors[c] - colors[c - 1]), threads, 0, stream>>>(v, ilu, colors[c - 1], colors[c]);
  }

  template <int K>
  void applyILU(const double* x, double* z) {
    for (size_t c = 1; c < colors.size(); ++c)
      solveILU<K, true><<<blocks(colors[c] - colors[c - 1]), threads, 0, stream>>>(
          v, ilu, colors[c - 1], colors[c], x, z);
    for (size_t c = colors.size() - 1; c > 0; --c)
      solveILU<K, false><<<blocks(colors[c] - colors[c - 1]), threads, 0, stream>>>(
          v, ilu, colors[c - 1], colors[c], x, z);
  }

  /// Build and upload the requested local scheduling data once per partition.
  void setupLUSGS(const Mesh& mesh) {
    int device = 0;
    if (o.mpiRank == 0) gpuErrChk(cudaGetDevice(&device));
    if (o.luSgs == LuSgs::Multicolor) {
      setupColors(mesh, luSgsColor);
      if (o.mpiRank == 0)
        std::cout << "CUDA LU-SGS MULTICOLOR scheduling, device " << device << ", "
                  << colors.size() - 1 << " color levels" << std::endl;
    } else if (o.luSgs == LuSgs::Line) {
      LuSgsLinePattern<D> pattern(mesh, o.points);
      forwardLevels = std::move(pattern.forwardOffsets);
      backwardLevels = std::move(pattern.backwardOffsets);
      luSgsLine = {upload(pattern.offsets), upload(pattern.rows), upload(pattern.rowLine), upload(pattern.forward),
                   upload(pattern.backward), o.points};
      luSgsWork = allocate<double>(size_t(o.points) * N);
      if (o.mpiRank == 0)
        std::cout << "CUDA LU-SGS LINE, device " << device << ", lines " << pattern.lines()
                  << ", singletons " << pattern.singletonLines << ", mean length " << pattern.meanLength()
                  << ", max length " << pattern.maxLength << ", colors " << forwardLevels.size() - 1 << std::endl;
    } else if (o.luSgs == LuSgs::Jacobi) {
      luSgsForward = allocate<double>(size_t(o.points) * N);
      luSgsWork = allocate<double>(size_t(o.points) * N);
      if (o.mpiRank == 0)
        std::cout << "CUDA LU-SGS JACOBI, device " << device << ", sweeps per triangle " << o.luSgsSweeps << std::endl;
    } else if (o.luSgs == LuSgs::Ras) {
      LuSgsRasPattern pattern(mesh, o.points, o.rasDomains);
      rasColors = std::move(pattern.colors);
      luSgsRas.domainOffsets = upload(pattern.domainOffsets);
      rasOffsets = std::move(pattern.domainOffsets);
      rasCoreOffsets = std::move(pattern.coreOffsets);
      luSgsRas.points = upload(pattern.points);
      luSgsRas.order = upload(pattern.order);
      luSgsRas.row = upload(pattern.row);
      luSgsRas.split = upload(pattern.split);
      luSgsRas.entry = upload(pattern.entry);
      luSgsWork = allocate<double>(size_t(pattern.scratchPoints) * N);
      if (o.mpiRank == 0)
        std::cout << "CUDA LU-SGS RAS partition-local scheduling, device " << device << ", subdomains "
                  << pattern.domains << ", overlap layers " << LuSgsRasPattern::overlapLayers
                  << ", repeated points " << pattern.repeatedPoints << std::endl;
    } else {
      LuSgsLevelPattern pattern(mesh, o.points);
      forwardLevels = std::move(pattern.forwardOffsets);
      backwardLevels = std::move(pattern.backwardOffsets);
      luSgsLevel.points = o.points;
      luSgsLevel.forward = upload(pattern.forward);
      luSgsLevel.backward = upload(pattern.backward);
      if (o.mpiRank == 0)
        std::cout << "CUDA LU-SGS LEVEL scheduling, device " << device << ", "
                  << forwardLevels.size() - 1 << " forward levels, "
                  << backwardLevels.size() - 1 << " backward levels" << std::endl;
    }
  }

  /// Apply both triangular sweeps in stream order, with one kernel launch per independent group.
  template <int K>
  void applyLUSGS(const double* x, double* z) {
    if (o.luSgs == LuSgs::Line) {
      for (size_t c = 1; c < forwardLevels.size(); ++c)
        solveLUSGSLine<K, true><<<blocks(forwardLevels[c] - forwardLevels[c - 1]), threads, 0, stream>>>(
            v, luSgsLine, forwardLevels[c - 1], forwardLevels[c], x, z, luSgsWork);
      for (size_t c = 1; c < backwardLevels.size(); ++c)
        solveLUSGSLine<K, false><<<blocks(backwardLevels[c] - backwardLevels[c - 1]), threads, 0, stream>>>(
            v, luSgsLine, backwardLevels[c - 1], backwardLevels[c], x, z, luSgsWork);
      return;
    }
    if (o.luSgs == LuSgs::Jacobi) {
      solveLUSGSJacobi<K>(v, o.points, o.luSgsSweeps, x, z, luSgsForward, luSgsWork, threads, stream);
      return;
    }
    if (o.luSgs == LuSgs::Ras) {
      for (unsigned d = 0; d < rasColors.size(); ++d) {
        const auto& offsets = rasColors[d];
        const unsigned base = rasOffsets[d], core = rasCoreOffsets[d + 1] - rasCoreOffsets[d];
        for (size_t c = 1; c < offsets.size(); ++c)
          solveLUSGS<K, true><<<blocks(offsets[c] - offsets[c - 1]), threads, 0, stream>>>(
              v, luSgsRas, d, base + offsets[c - 1], base + offsets[c], x, luSgsWork);
        for (size_t c = offsets.size() - 1; c > 0; --c)
          solveLUSGS<K, false><<<blocks(offsets[c] - offsets[c - 1]), threads, 0, stream>>>(
              v, luSgsRas, d, base + offsets[c - 1], base + offsets[c], x, luSgsWork);
        restrictLUSGS<K><<<blocks(core), threads, 0, stream>>>(v, luSgsRas, d, core, luSgsWork, z);
      }
      return;
    }
    if (o.luSgs == LuSgs::Multicolor) {
      for (size_t c = 1; c < colors.size(); ++c)
        solveLUSGS<K, true><<<blocks(colors[c] - colors[c - 1]), threads, 0, stream>>>(
            v, luSgsColor, colors[c - 1], colors[c], x, z);
      for (size_t c = colors.size() - 1; c > 0; --c)
        solveLUSGS<K, false><<<blocks(colors[c] - colors[c - 1]), threads, 0, stream>>>(
            v, luSgsColor, colors[c - 1], colors[c], x, z);
      return;
    }
    auto sweep = [&](auto direction, const auto& levels) {
      constexpr bool forward = decltype(direction)::value;
      for (size_t level = 1; level < levels.size(); ++level) {
        const unsigned begin = levels[level - 1], end = levels[level];
        if constexpr (K == 5) {
          constexpr auto op = forward ? flow_rows::Operation::Forward : flow_rows::Operation::Backward;
          const auto* rows = forward ? luSgsLevel.forward : luSgsLevel.backward;
          flow_rows::launch<op>(v, flowIndex, rows, begin, end, o.points, x, z, stream);
        } else {
          solveLUSGS<K, forward><<<blocks(end - begin), threads, 0, stream>>>(v, luSgsLevel, begin, end, x, z);
        }
      }
    };
    sweep(std::true_type{}, forwardLevels);
    sweep(std::false_type{}, backwardLevels);
  }

  template <int K>
  KrylovSystem system() const {
    constexpr unsigned t = fgmres::threads;
    const size_t size = size_t(o.points) * K;
    const unsigned grid = std::min<size_t>(1024, (size + t - 1) / t);
    return {size, basis, directions, v.increment, hessenberg, K == N ? v.residual : v.scalarRes,
            v.krylov, stream, grid, o.window + 1};
  }

  template <int K>
  void prepareLinear() {
    if (o.ilu) buildILU<K>();
    if (o.luSgs == LuSgs::Line) {
      const unsigned lines = forwardLevels.back();
      buildLUSGSLine<K><<<blocks(lines), threads, 0, stream>>>(v, luSgsLine, lines);
    }
  }

  template <int K>
  void direction(unsigned i, bool restart) {
    const size_t offset = size_t(i) * o.points * K;
    v.localZ = restart ? v.increment : directions + offset;
    if (restart) return;
    if (o.ilu)
      applyILU<K>(basis + offset, v.localZ);
    else if (o.luSgs != LuSgs::None)
      applyLUSGS<K>(basis + offset, v.localZ);
    else
      precondition<K><<<blocks(o.points), threads, 0, stream>>>(o.points, v, basis + offset, v.localZ);
  }

  template <int K>
  void solveLocal() {
    prepareLinear<K>();
    auto apply = [&](unsigned i, bool restart) {
      direction<K>(i, restart);
      auto* w = basis + (restart ? 0 : size_t(i + 1) * o.points * K);
      if constexpr (K == N)
        multiplyFlow(o.points, v, v.localZ, w, stream, nullptr, flowIndex);
      else
        applyTurbulence<K><<<blocks(o.points), threads, 0, stream>>>(o.points, v, v.localZ, w);
    };
    auto each = [&](auto action) { action(system<K>()); };
    solveFGMRES(o.steps, o.window, o.tolerance, o.checkLinearResidual, each, apply, [](unsigned, auto) {});
  }

  template <int K>
  void turbulence(unsigned grid) {
    if (o.turbLimiter.pointwise()) limit<true>();
    assembleTurbulence<K><<<grid, threads, 0, stream>>>(o, v);
    if (o.partitioned()) return;
    if (o.periodic) {
      for (unsigned pair = 0; pair < o.periodicPairs; ++pair)
        completePeriodicTurbulence<K><<<grid, threads, 0, stream>>>(o, v, pair);
      preparePeriodicTurbulence<K><<<grid, threads, 0, stream>>>(o, v);
    }
    if (o.steps) solveLocal<K>();
    updateTurbulence<K><<<grid, threads, 0, stream>>>(o, v);
    if (o.overset) {
      projectLocal<K>();
      projectFinish<K>();
    }
    if (o.periodic && o.steps)
      for (unsigned pair = 0; pair < o.periodicPairs; ++pair)
        copyPeriodicTurbulence<K><<<blocks(o.faces), threads, 0, stream>>>(o, v, pair);
    if constexpr (K == 2) {
      /*--- Refresh thermodynamics after the segregated k update. ---*/
      initialize<<<grid, threads, 0, stream>>>(o, v);
      refreshGradients();
      blendSST<<<grid, threads, 0, stream>>>(o, v);
    }
  }

  template <bool Implicit, FluxScheme S>
  void launchFlux() {
    constexpr bool centered = S == FluxScheme::Jst || S == FluxScheme::JstKe;
    if constexpr (centered) {
      jstPrepare<D, S == FluxScheme::JstKe><<<blocks(o.stencil), threads, 0, stream>>>(o, v);
      if (o.periodic) {
        for (unsigned p = 0; p < o.periodicPairs; ++p)
          completePeriodicJst<D, S == FluxScheme::JstKe><<<blocks(o.stencil), threads, 0, stream>>>(o, v, p);
        normalizeJstSensor<<<blocks(o.stencil), threads, 0, stream>>>(o, v);
      }
    }
    if constexpr (S == FluxScheme::Msw) {
      mswPrepare<<<blocks(o.stencil), threads, 0, stream>>>(o, v);
      for (unsigned p = 0; p < o.periodicPairs; ++p)
        completePeriodicMsw<D><<<blocks(o.stencil), threads, 0, stream>>>(o, v, p);
    }
    evaluateEdges<D, Implicit, S><<<blocks(o.edges), threads, 0, stream>>>(o, v);
    // CDriver pairs centered interior fluxes with Roe boundary numerics.
    assemble<D, Implicit, centered ? FluxScheme::Roe : S><<<blocks(o.points), threads, 0, stream>>>(o, v);
  }

  template <bool Implicit>
  void iterate() {
    const unsigned grid = blocks(o.points);
    if (o.inc) betaMaximum<<<1, threads, 0, stream>>>(o, v);
    // Flow and scalar fields are both still at the start of this sweep.
    if (o.wang() && !o.partitioned()) localRanges();
    if (v.dissipation && (!o.partitioned() || !o.ducros())) prepareDissipation();
    if (o.flowLimiter.pointwise()) limit<false>();
    switch (o.scheme) {
      case FluxScheme::Roe: launchFlux<Implicit, FluxScheme::Roe>(); break;
      case FluxScheme::Ausm: launchFlux<Implicit, FluxScheme::Ausm>(); break;
      case FluxScheme::AusmUp: launchFlux<Implicit, FluxScheme::AusmUp>(); break;
      case FluxScheme::Hllc: launchFlux<Implicit, FluxScheme::Hllc>(); break;
      case FluxScheme::Sw: launchFlux<Implicit, FluxScheme::Sw>(); break;
      case FluxScheme::Msw: launchFlux<Implicit, FluxScheme::Msw>(); break;
      case FluxScheme::Jst: launchFlux<Implicit, FluxScheme::Jst>(); break;
      case FluxScheme::JstKe: launchFlux<Implicit, FluxScheme::JstKe>(); break;
    }
    if (o.periodic) {
      if (o.partitioned()) return;
      periodicRows<Implicit>();
    }
    if constexpr (Implicit) {
      if (o.partitioned()) return;
      solveLocal<N>();
    }
    advanceFlow<Implicit>();
  }

  template <bool Implicit>
  void periodicPair(unsigned pair) {
    completePeriodic<D, Implicit><<<blocks(o.points), threads, 0, stream>>>(o, v, pair);
  }

  template <bool Implicit>
  void finishPeriodicRows() {
    projectPeriodicWalls<D, Implicit><<<blocks(o.points), threads, 0, stream>>>(o, v);
  }

  template <bool Implicit>
  void periodicRows() {
    for (unsigned pair = 0; pair < o.periodicPairs; ++pair) periodicPair<Implicit>(pair);
    finishPeriodicRows<Implicit>();
  }

  template <int K, class Result>
  void reportPerVolume(const double* residual, Result* result) {
    const unsigned grid = blocks(o.points);
    volumeResidualSquares<K, false><<<grid, threads, 0, stream>>>(o.points, residual, v.fullVolume, partial, result, v.overset);
    volumeResidualSquares<K, true><<<1, threads, 0, stream>>>(grid, residual, v.fullVolume, partial, result, v.overset);
  }

  void reportScalars() {
    scalarStats<<<o.scalars, threads, 0, stream>>>(o, v);
    if (o.residualPerVolume && o.sa) reportPerVolume<1>(v.scalarRes, v.stats);
    if (o.residualPerVolume && o.sst) reportPerVolume<2>(v.scalarRes, v.stats);
  }

  template <bool Implicit>
  void advanceFlow() {
    const unsigned grid = blocks(o.points);
    advance<D, Implicit><<<grid, threads, 0, stream>>>(o, v);
    reducePoints<D><<<grid, threads, 0, stream>>>(o, v.residual, v.rawDt, partial, v.overset);
    finishReport<D><<<1, threads, 0, stream>>>(o, partial, grid, v.krylov, v.report);
    if (o.residualPerVolume) reportPerVolume<N>(v.residual, v.report);
    if (!o.partitioned()) {
      if (Implicit && o.periodic)
        for (unsigned pair = 0; pair < o.periodicPairs; ++pair)
          copyPeriodicState<<<blocks(o.faces), threads, 0, stream>>>(o, v, pair);
      if (o.overset) {
        projectLocal<N>();
        projectFinish<N>();
      }
      finishIteration();
    }
  }

  /*--- Multi-GPU partitions refresh the halo before computing the next
   * gradients and viscous wall loads. The single-device graph includes both. ---*/
  void finishIteration() {
    const unsigned grid = blocks(o.points);
    // Match the CPU output sweep: updated density, previous velocity
    // gradients and eddy viscosity, before the turbulence update.
    if (o.outputDissipation) roeSensors<true><<<grid, threads, 0, stream>>>(o, v);
    if (o.viscous || o.muscl) refreshGradients(o.sst);
    if (o.viscous && o.faces) wallStress<<<blocks(o.faces), threads, 0, stream>>>(o, v);
    if (o.faces) {
      const dim3 gridLoads(blocks(o.faces), o.viscous ? 3 : 1);
      sumLoads<D><<<gridLoads, threads, 0, stream>>>(o, v.faces, v.state, loads, v.traction, v.mixsur);
    }
    if (o.scalars) {
      if (o.sa) turbulence<1>(grid);
      else if (o.sst) turbulence<2>(grid);
      else {
        speciesResidual<<<grid, threads, 0, stream>>>(o, v);
        speciesUpdate<<<grid, threads, 0, stream>>>(o, v);
      }
      if (!o.partitioned()) reportScalars();
    }
    if (!o.partitioned() && o.adaptive) {
      decideCfl<D><<<1, 1, 0, stream>>>(o, v.report, v.stats, v.adapt);
      updateCfl();
    }
    if (!o.partitioned()) finishLoads<D><<<blocks(loadCount), threads, 0, stream>>>(o, loads);
    gpuErrChk(cudaPeekAtLastError());
  }

 public:
  ResidentEuler(const Mesh& mesh, Options options, const double* solution) : o(options) {
    const size_t size = size_t(o.points) * N, fluxSize = size_t(o.edges) * N;
    gpuErrChk(cudaStreamCreate(&stream));
    const auto* resident = mesh.deviceMesh.get();
    v.edges = resident ? resident->solverEdges : upload(mesh.edges);
    auto* faces = upload(mesh.faces);
    v.faces = faces;
    v.row = resident ? resident->pointOffsets : upload(mesh.row);
    v.boundary = upload(mesh.boundary);
    v.incident = resident ? resident->incident : upload(mesh.incident);
    v.volume = resident ? resident->volumes : upload(mesh.volume);
    v.fullVolume = o.periodic ? upload(mesh.fullVolume) : v.volume;
    if (o.sa || o.sst) v.flowTurb = allocate<double>(size_t(o.points) * o.scalars);
    v.solution = allocate(size_t(o.nodes) * N, mesh.initializeSolution ? nullptr : solution);
    if (o.dualOrder) {
      v.afterFirst = allocate<unsigned char>(1);
      gpuErrChk(cudaMemset(v.afterFirst, 0, 1));
      v.prev = allocate(size, mesh.initializeSolution ? nullptr : solution);
      if (o.dualOrder == 2) v.older = allocate(size, mesh.initializeSolution ? nullptr : solution);
      v.prevTurb = mesh.initializeSolution ? allocate<double>(mesh.scalar.size()) : upload(mesh.scalar);
      if (o.dualOrder == 2) v.olderTurb = mesh.initializeSolution ? allocate<double>(mesh.scalar.size()) : upload(mesh.scalar);
    }
    v.state = allocate<State<D>>(o.nodes);
    if (!mesh.physical.empty()) {
      v.physical = upload(mesh.physical);
      v.sensor = allocate<double>(o.stencil);
      if (o.scheme != FluxScheme::Msw) {
        v.lambda = allocate<double>(o.stencil);
        v.neighbors = allocate<double>(o.stencil);
        if (o.periodic) v.sensorDenominator = allocate<double>(o.stencil);
      }
      if (o.scheme == FluxScheme::Jst) v.laplacian = allocate<double>(size_t(o.stencil) * N);
    }
    if (o.periodic) v.periodicNode = upload(mesh.periodicNode);
    const size_t matrixRows = o.periodic ? o.nodes : o.points;
    v.residual = allocate<double>(matrixRows * N);
    v.rawDt = allocate<double>(o.points);
    v.dt = allocate<double>(matrixRows);
    v.radius = allocate<double>(o.edges);
    v.flux = allocate<double>(fluxSize);
    if (o.inc) {
      v.beta = allocate<double>(1);
      v.rawResidual = allocate<double>(size);
    }
    if (mesh.deviceWall) {
      // Allocate once in the final partition order, including all halo layers.
      // The wall backend writes directly into the array used by the CUDA graph.
      if (resident)
        v.coord = resident->coordinates;
      else
        v.coord = upload(mesh.coord);
      v.distance = allocate<double>(o.nodes);
      bool merge = false;
      for (const auto& source : mesh.deviceWall->sources) {
        if (!mesh.deviceWall->query(source.data(), static_cast<int>(source.size()), v.coord, o.nodes,
                                    v.distance, merge, stream))
          throw std::runtime_error("Resident cuBQL wall query failed");
        merge = true;
      }
      if (!merge) gpuErrChk(cudaMemsetAsync(v.distance, 0, size_t(o.nodes) * sizeof(double), stream));
    } else {
      v.distance = upload(mesh.distance);
    }
    v.sharp = upload(mesh.sharp);
    if (o.dissipation != RoeDissipation::Standard) {
      v.dissipation = allocate<double>(o.stencil);
      v.maxLength = upload(mesh.maxLength);
      if (o.ducros()) {
        v.ducros = allocate<double>(o.stencil);
        v.sensor = allocate<double>(o.stencil);
      }
    }
    if (o.muscl) v.firstOrder = allocate<unsigned char>(o.edges);
    if (o.viscous || o.muscl) {
      if (resident)
        v.coord = resident->coordinates;
      else if (!mesh.deviceWall)
        v.coord = upload(mesh.coord);
      const size_t rows = size_t(o.stencil) * (D + 1 + o.scalars + o.reconVars);
      v.grad = allocate<double>(rows * D);
      v.recon = o.gradient == o.reconstruction ? v.grad : allocate<double>(rows * D);
      if (o.flowLimiter.pointwise() || o.turbLimiter.pointwise()) v.limiter = allocate<double>(rows);
      if (o.limitCutoff) v.pastLimit = allocate<unsigned char>(1);
      if (o.wang()) {
        v.ranges = allocate<double>(2 * fieldCount());
        rangeScratch = allocate<double>(2 * fieldCount() * rangeBlocks());
      }
    }
    if (o.viscous) {
      v.viscRadius = allocate<double>(o.edges);
      v.traction = allocate<double>(size_t(o.faces) * D);
    }
    if (o.scalars) {
      v.far = allocate<State<D>>(o.faces);
      v.scalar = mesh.initializeSolution ? allocate<double>(mesh.scalar.size()) : upload(mesh.scalar);
      v.scalarRes = allocate<double>(mesh.scalar.size());
      if (mesh.deviceWall && o.sst) {
        v.eddy = allocate<double>(o.nodes);
        v.blend = allocate<double>(o.nodes);
      } else {
        v.eddy = upload(mesh.eddy);
        v.blend = upload(mesh.blend);
      }
      v.stats = allocate<ScalarReport>(1);
      gpuErrChk(cudaMemset(v.stats, 0, sizeof(ScalarReport)));
    }
    if (o.overset) setupOverset(mesh.overset);
    v.mixsur = upload(mesh.mixsur);
    v.report = allocate<Report>(1);
    loadCount = (o.monitors + 1) * (o.viscous ? 3 : 1);
    loads = allocate<Loads>(loadCount);
    if (o.viscous) v.buffet = allocate<double>(o.monitors + 1);
    partial = allocate<Partial>(blocks(o.points));
    if (o.steps) {
      v.left = allocate<double>(fluxSize * N);
      v.right = allocate<double>(fluxSize * N);
      v.diagonal = allocate<double>(matrixRows * N * N);
      v.inverse = allocate<double>(size * N);
      v.increment = allocate<double>(o.amgx || o.checkLinearResidual || o.steps > o.window ? size_t(o.nodes) * N : size);
      // AmgX owns each enabled system's Krylov basis. Keep a shared vector
      // for true residuals and native workspace only for native SA/SST.
      const size_t nativeSize = o.amgx ? (o.amgxTurb ? 0 : size_t(o.points) * o.scalars) : size;
      basis = allocate<double>(std::max(size, nativeSize * (o.window + 1)));
      hessenberg = allocate<double>(size_t(o.window + 1) * o.window);
      if (o.ilu) ilu.factors = allocate<double>(setupColors(mesh, ilu) * N * N);
      if (o.luSgs != LuSgs::None) setupLUSGS(mesh);
      /*--- A direction only needs ghosts until its matrix product finishes.
       * Borrow the next column's prefix and reserve a tail for the last one. ---*/
      const size_t ghosts = size_t(o.nodes - o.points) * N;
      if (nativeSize) {
        directions = allocate<double>(nativeSize * o.window + ghosts);
        if (ghosts) gpuErrChk(cudaMemset(directions, 0, (nativeSize * o.window + ghosts) * sizeof(double)));
      }
      v.krylov = allocate<KrylovData>(1);
    }

    /*--- Capture the fixed sequence once. Krylov convergence and all scalar
     * dependencies are on the device, so no host reads interrupt the graph. ---*/
    if constexpr (D == 3) {
      const char* setting = std::getenv("SU2_CUDA_FLOW_INDEX");
      if (o.steps && !o.amgx && o.luSgs == LuSgs::Level && o.points && (!setting || std::string(setting) != "0")) {
        const size_t entries = mesh.row[o.points];
        auto* column = allocate<unsigned>(entries + o.points);
        auto* split = column + entries;
        flowIndex = {column, split};
        flow_rows::buildIndex<<<blocks(o.points), threads, 0, stream>>>(v, o.points, column, split);
        gpuErrChk(cudaPeekAtLastError());
        if (o.mpiRank == 0)
          std::cout << "CUDA shared flow index for SpMV and LEVEL LU-SGS, " << entries << " entries, "
                    << (entries + o.points) * sizeof(unsigned) << " bytes" << std::endl;
      }
    }
    if (o.adaptive) {
      v.localCfl = allocate<double>(o.points);
      v.relax = allocate<double>(o.points);
      v.adapt = allocate<CflHistory>(1);
      cflPartial = allocate<CflStats>(rangeBlocks());
      resetAdaptation();
    }
    gpuErrChk(cudaMemsetAsync(v.report, 0, sizeof(Report), stream));
    mainFactors = setupGeometry(o.gradient);
    if (v.recon != v.grad) reconFactors = setupGeometry(o.reconstruction);
    if (mesh.initializeSolution) {
      initializeUniform<<<blocks(o.nodes), threads, 0, stream>>>(o, v, mesh.initialState);
      if (o.dualOrder) {
        const auto bytes = size * sizeof(double);
        gpuErrChk(cudaMemcpyAsync(v.prev, v.solution, bytes, cudaMemcpyDeviceToDevice, stream));
        if (o.dualOrder == 2) gpuErrChk(cudaMemcpyAsync(v.older, v.solution, bytes, cudaMemcpyDeviceToDevice, stream));
        const auto scalarBytes = mesh.scalar.size() * sizeof(double);
        if (scalarBytes) {
          gpuErrChk(cudaMemcpyAsync(v.prevTurb, v.scalar, scalarBytes, cudaMemcpyDeviceToDevice, stream));
          if (o.dualOrder == 2)
            gpuErrChk(cudaMemcpyAsync(v.olderTurb, v.scalar, scalarBytes, cudaMemcpyDeviceToDevice, stream));
        }
      }
    }
    initialize<<<blocks(o.nodes), threads, 0, stream>>>(o, v);
    if (o.muscl) gpuErrChk(cudaMemsetAsync(v.firstOrder, 0, o.edges, stream));
    if (o.viscous || o.muscl) refreshGradients();
    su2wall::Timeline<3> timing;
    if (o.sst && (mesh.deviceWall || o.overset)) {
      timing.Mark(stream, nullptr);
      if (mesh.deviceWall && o.faces) initializeWallSpacing<<<blocks(o.faces), threads, 0, stream>>>(o, v, faces);
      gpuErrChk(cudaPeekAtLastError());
      timing.Mark(stream, "sst_spacing");
      blendSST<<<blocks(o.stencil), threads, 0, stream>>>(o, v);
      timing.Mark(stream, "sst_blend_eddy");
    }
    gpuErrChk(cudaPeekAtLastError());
    gpuErrChk(cudaStreamSynchronize(stream));
    timing.Report();
    cudaGraph_t graph;
    gpuErrChk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gpuErrChk(cudaMemsetAsync(loads, 0, loadCount * sizeof(Loads), stream));
    if (o.viscous) {
      gpuErrChk(cudaMemsetAsync(v.buffet, 0, (o.monitors + 1) * sizeof(double), stream));
    }
    if (o.steps)
      iterate<true>();
    else
      iterate<false>();
    gpuErrChk(cudaStreamEndCapture(stream, &graph));
    gpuErrChk(cudaGraphInstantiate(&stepGraph, graph, nullptr, nullptr, 0));
    gpuErrChk(cudaGraphDestroy(graph));
    if (!o.partitioned() && !probeExpected.empty()) {
      std::swap(v.solution, v.residual);
      projectLocal<N>();
      projectFinish<N>(true);
      reportOversetProbe(checkOversetProbe());
    }
  }

  ~ResidentEuler() override {
    gpuErrChk(cudaGraphExecDestroy(stepGraph));
    gpuErrChk(cudaStreamDestroy(stream));
    for (auto* ptr : allocations) {
      gpuErrChk(cudaFree(ptr));
    }
  }

  void Step(Report& report, Loads* output, ScalarReport* extra, double* buffet, bool pastLimit) override {
    /*--- A failure is terminal. Keep its flag across kernels, including initialization. ---*/
    launchStep(pastLimit);
    readSummary(report, output, extra, buffet);
  }

  void readSummary(Report& report, Loads* output, ScalarReport* extra, double* buffet) {
    if (buffet) {
      gpuErrChk(cudaMemcpyAsync(buffet, v.buffet, (o.monitors + 1) * sizeof(double), cudaMemcpyDeviceToHost, stream));
    }
    if (extra) {
      gpuErrChk(cudaMemcpyAsync(extra, v.stats, sizeof(ScalarReport), cudaMemcpyDeviceToHost, stream));
    }
    gpuErrChk(cudaMemcpyAsync(&report, v.report, sizeof(Report), cudaMemcpyDeviceToHost, stream));
    gpuErrChk(cudaMemcpyAsync(output, loads, loadCount * sizeof(Loads), cudaMemcpyDeviceToHost, stream));
    gpuErrChk(cudaStreamSynchronize(stream));
  }

  void EndTimeStep() override {
    if (!o.dualOrder) return;
    if (o.adaptive) resetAdaptation();
    /*--- Captured pointers remain fixed. Rotate values only after the last
     * pseudo-iteration, keeping both time levels in device memory. ---*/
    auto shift = [&](double* older, double* prev, const double* current, size_t width) {
      const size_t bytes = size_t(o.points) * width * sizeof(double);
      if (older) gpuErrChk(cudaMemcpyAsync(older, prev, bytes, cudaMemcpyDeviceToDevice, stream));
      gpuErrChk(cudaMemcpyAsync(prev, current, bytes, cudaMemcpyDeviceToDevice, stream));
    };
    gpuErrChk(cudaMemsetAsync(v.afterFirst, 1, 1, stream));
    shift(v.older, v.prev, v.solution, N);
    if (o.scalars) shift(v.olderTurb, v.prevTurb, v.scalar, o.scalars);
    gpuErrChk(cudaStreamSynchronize(stream));
  }

  void ScaleWallUnits(std::vector<double>& values) const override {
    if (!o.faces || values.empty()) return;
    const auto bytes = values.size() * sizeof(double);
    double* units = nullptr;
    gpuErrChk(cudaMalloc(&units, bytes));
    gpuErrChk(cudaMemcpyAsync(units, values.data(), bytes, cudaMemcpyHostToDevice, stream));
    scaleWallUnits<<<blocks(o.faces), threads, 0, stream>>>(v.faces, o.faces, o.points, units);
    gpuErrChk(cudaPeekAtLastError());
    gpuErrChk(cudaMemcpyAsync(values.data(), units, bytes, cudaMemcpyDeviceToHost, stream));
    gpuErrChk(cudaStreamSynchronize(stream));
    gpuErrChk(cudaFree(units));
  }

  void Download(double* solution, double* residual, double* dt, double* scalar, double* scalarRes,
                double* eddy, double* dissipation, double* cfl, double* flowTurb) const override {
    if (v.flowTurb)
      gpuErrChk(cudaMemcpy(flowTurb, v.flowTurb, size_t(o.points) * o.scalars * sizeof(double), cudaMemcpyDeviceToHost));
    if (o.adaptive) gpuErrChk(cudaMemcpy(cfl, v.localCfl, size_t(o.points) * sizeof(double), cudaMemcpyDeviceToHost));
    if (o.outputDissipation)
      gpuErrChk(cudaMemcpy(dissipation, v.dissipation, size_t(o.points) * sizeof(double), cudaMemcpyDeviceToHost));
    if (o.scalars) {
      const size_t length = size_t(o.points) * o.scalars * sizeof(double);
      gpuErrChk(cudaMemcpy(scalar, v.scalar, length, cudaMemcpyDeviceToHost));
      gpuErrChk(cudaMemcpy(scalarRes, v.scalarRes, length, cudaMemcpyDeviceToHost));
    }
    if (v.eddy) {
      gpuErrChk(cudaMemcpy(eddy, v.eddy, size_t(o.points) * sizeof(double), cudaMemcpyDeviceToHost));
    }
    const size_t bytes = size_t(o.points) * N * sizeof(double);
    gpuErrChk(cudaMemcpy(solution, v.solution, bytes, cudaMemcpyDeviceToHost));
    gpuErrChk(cudaMemcpy(residual, o.inc ? v.rawResidual : v.residual, bytes, cudaMemcpyDeviceToHost));
    gpuErrChk(cudaMemcpy(dt, v.dt, size_t(o.points) * sizeof(double), cudaMemcpyDeviceToHost));
  }
};

#include "su2_partition.cuh"

}  // namespace

bool AmgxAvailable() {
#ifdef SU2_CUDA_AMGX
  return true;
#else
  return false;
#endif
}

std::unique_ptr<DeviceEuler> MakeEuler(unsigned dim, const Mesh& mesh, const Options& o, const double* solution) {
  if (o.partitioned()) {
    int count = 0;
    gpuErrChk(cudaGetDeviceCount(&count));
    if (mesh.peers.empty() && o.devices > static_cast<unsigned>(count)) return nullptr;
    if (dim == 2) return std::make_unique<PartitionedEuler<2>>(mesh, o, solution);
    return std::make_unique<PartitionedEuler<3>>(mesh, o, solution);
  }
  if (dim == 2) return std::make_unique<ResidentEuler<2>>(mesh, o, solution);
  return std::make_unique<ResidentEuler<3>>(mesh, o, solution);
}

}  // namespace su2gpu
