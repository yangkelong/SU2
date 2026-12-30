/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#ifdef SU2_NEMO_CUSOLVER
#include <cusolverDn.h>
#endif
#include <climits>
#ifdef SU2_CUDA_NCCL
#include <nccl.h>
#endif
#ifdef SU2_CUDA_MPI
#include <mpi.h>
#if defined(OMPI_MAJOR_VERSION) && __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#endif
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <type_traits>
#include "../../../Common/include/linear_algebra/GPUComms.cuh"
#include "su2_krylov.cuh"
#include <stdexcept>
#include <string>
#include "../../include/fluid/cuda/NEMOTransport.cuh"
#include "../../include/numerics/NEMO/NEMO_species_limiter.hpp"
#include "nemo_device.hpp"
#include "../../../Common/include/physics/NEMOTransferJac.hpp"

namespace su2gpu::nemo {
namespace {

void Check(cudaError_t code, const char* what) {
  if (code != cudaSuccess)
    throw std::runtime_error(std::string("CUDA NEMO ") + what + ": " + cudaGetErrorString(code));
}

template <class T>
struct Buffer {
  T* data = nullptr;
  size_t bytes;
  explicit Buffer(size_t count, const T* src = nullptr) : bytes(count * sizeof(T)) {
    if (count) Check(cudaMalloc(&data, bytes), "allocation");
    if (count && src) {
      auto rc = cudaMemcpy(data, src, bytes, cudaMemcpyHostToDevice);
      if (rc != cudaSuccess) {
        cudaFree(data);
        Check(rc, "upload");
      }
    }
  }
  explicit Buffer(const std::vector<T>& v) : Buffer(v.size(), v.data()) {}
  ~Buffer() { if (data) cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Read(T* dst) const { Check(cudaMemcpy(dst, data, bytes, cudaMemcpyDeviceToHost), "download"); }
};

#include "nemo_connectivity.cuh"
#include "nemo_exchange.cuh"
#include "nemo_periodic.cuh"

__global__ void PointDegree(size_t n, const size_t* offsets, double* degree) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) degree[i] = double(offsets[i + 1] - offsets[i]);
}

template <unsigned ns, unsigned dim>
__global__ void Primitive(size_t n, const Gas* gas, double* state, double* prim, double* eve, int* invalid,
                          const double* base, Stats* stats) {
  constexpr unsigned nv = ns + dim + 2, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  auto* u = state + nv * i;
  auto* v = prim + np * i;
  // Fine-level corrections and restricted states may contain negative
  // partial densities. Match Cons2PrimVar at the point of recovery, not
  // before a newly computed coarse correction is prolonged.
  if (base) {
    for (int s = 0; s < ns; ++s) if (u[s] < 0.) {
      u[s] = 1.e-20;
      atomicAdd(&stats->clipped, 1u);
    }
  }
  bool equilibrium = false;
  if (!ConsToPrim<dim>(*gas, u, v, eve + ns * i, base ? &equilibrium : nullptr)) {
    // SetPrimVar restores only the failed node, from this step's Solution_Old.
    if (!base) {
      atomicExch(invalid, 1);
      return;
    }
    for (unsigned k = 0; k < nv; ++k) u[k] = base[nv * i + k];
    if (!ConsToPrim<dim>(*gas, u, v, eve + ns * i, &equilibrium)) {
      atomicExch(invalid, 1);
      return;
    }
    atomicAdd(&stats->restored, 1u);
  }
  if (equilibrium) atomicAdd(&stats->equilibrated, 1u);
}

template <unsigned ns, unsigned dim>
struct AusmInterface {
  double area, unit[dim], vl = 0, vr = 0, a, b, ml, mr;
  __device__ AusmInterface(const double* normal, const double* l, const double* r) {
    constexpr unsigned sound = ns + dim + 5;
    area = Area<dim>(normal);
    for (unsigned d = 0; d < dim; ++d) {
      unit[d] = normal[d] / area;
      vl += l[ns + 2 + d] * unit[d];
      vr += r[ns + 2 + d] * unit[d];
    }
    a = vl / l[sound];
    b = vr / r[sound];
    ml = fabs(a) <= 1 ? 0.25 * (a + 1) * (a + 1) : 0.5 * (a + fabs(a));
    mr = fabs(b) <= 1 ? -0.25 * (b - 1) * (b - 1) : 0.5 * (b - fabs(b));
  }
};

// First-order CUpwAUSM_NEMO, shared by interior edges, far field and supersonic boundaries.
template <unsigned ns, unsigned dim>
__device__ inline void AusmFlux(const double* normal, const double* l, const double* r,
                                const double* el, const double* er, double* f) {
  constexpr unsigned en = ns + dim, p = en + 2, rho = p + 1, h = p + 2, sound = p + 3;
  const AusmInterface<ns, dim> face(normal, l, r);
  const double a = face.a, b = face.b, ml = face.ml, mr = face.mr, area = face.area;
  const auto* unit = face.unit;
  const double pl = fabs(a) <= 1 ? 0.25 * l[p] * (a + 1) * (a + 1) * (2 - a)
                                 : 0.5 * l[p] * (a + fabs(a)) / a;
  const double pr = fabs(b) <= 1 ? 0.25 * r[p] * (b - 1) * (b - 1) * (2 + b)
                                 : 0.5 * r[p] * (b - fabs(b)) / b;
  const double left = (ml + mr) * l[sound], right = (ml + mr) * r[sound];
  const double fl = left + fabs(left), fr = right - fabs(right);
  double evl = 0, evr = 0;
  for (unsigned s = 0; s < ns; ++s) {
    f[s] = 0.5 * (fl * l[s] + fr * r[s]) * area;
    evl += l[s] * el[s] / l[rho];
    evr += r[s] * er[s] / r[rho];
  }
  for (unsigned d = 0; d < dim; ++d) {
    f[ns + d] = 0.5 * (fl * (l[rho] * l[ns + 2 + d]) + fr * (r[rho] * r[ns + 2 + d])) * area;
    f[ns + d] += (pl + pr) * unit[d] * area;
  }
  f[en] = 0.5 * (fl * (l[rho] * l[h]) + fr * (r[rho] * r[h])) * area;
  f[en + 1] = 0.5 * (fl * (l[rho] * evl) + fr * (r[rho] * evr)) * area;
}

template <unsigned ns, unsigned dim>
__global__ void Ausm(size_t n, const Edge* edges, const double* prim, const double* eve, double* flux) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  constexpr unsigned nv = ns + dim + 2, np = nv + 6;
  const auto& e = edges[i];
  const size_t l = e.left, r = e.right;
  AusmFlux<ns, dim>(e.normal, prim + l * np, prim + r * np, eve + l * ns, eve + r * ns, flux + i * nv);
}

#include "nemo_boundary.cuh"
#include "nemo_axisymmetric.cuh"

struct Stage {
  const double *timeN, *timeNm1;
  double* base;
  double* accumulated;
  double alpha, weight;
  bool last;
  double* forcing;
  bool defectOnly;
};

template <unsigned ns, unsigned nv>
__device__ inline void AdvanceValue(size_t i, unsigned k, double* state, double rhs, Stage stage, const double* dt,
                                     double vol, Options opt) {
  auto& value = state[i * nv + k];
  const auto q = i * nv + k;
  const double delta = (dt ? dt[i] : opt.dt) / vol;
  if (stage.accumulated) {
    stage.accumulated[q] += (-stage.weight * delta) * rhs;
    value = stage.last ? stage.accumulated[q] : stage.base[q] + (-stage.alpha * delta) * rhs;
  } else {
    value = stage.base[q] - rhs * delta * stage.alpha;
  }
  if (!opt.coarse && k < ns && value < 0) value = 1.e-20;
}

// CIntegration::Space_Integration assembles slip and symmetry *after*
// completing periodic residuals, including on passive corner rows.
template <unsigned ns, unsigned dim>
__global__ void PeriodicWallResidual(size_t n, Connectivity mesh, const double* v, double* residual, double sign) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  constexpr unsigned nv = ns + dim + 2;
  for (size_t j = mesh.boundaryOffsets[i]; j < mesh.boundaryOffsets[i+1]; ++j) {
    const auto& b = mesh.boundaries[j];
    if (b.exterior != Boundary::wall) continue;
    const double area = Area<dim>(b.normal);
    for (unsigned d = 0; d < dim; ++d)
      residual[i*nv+ns+d] += sign*v[i*(nv+6)+nv]*(b.normal[d]/area)*area;
  }
}

template <unsigned ns, unsigned nv>
__global__ void AdvancePeriodic(size_t n, double* state, const double* r, Stage stage, const double* dt,
                                const double* volume, Options opt) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    for (unsigned k = 0; k < nv; ++k) AdvanceValue<ns,nv>(i,k,state,r[i*nv+k],stage,dt,volume[i],opt);
}

template <unsigned ns, unsigned dim>
__global__ void Advance(size_t n, const Gas* gas, Options opt, Connectivity mesh, const double* volume,
                        const double* flux, const double* prim, const double* eve, double* residual, double* state, const double* dt,
                        Stage stage) {
  constexpr unsigned nv = ns + dim + 2, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double r[nv]{};
  for (size_t j = mesh.offsets[i]; j < mesh.offsets[i + 1]; ++j) {
    const int id = mesh.incidence[j];
    const double* f = flux + size_t(abs(id) - 1) * nv;
    for (unsigned k = 0; k < nv; ++k) r[k] += id > 0 ? f[k] : -f[k];
  }
  if (opt.viscous) {
    for (size_t j = mesh.offsets[i]; j < mesh.offsets[i + 1]; ++j) {
      const int id = mesh.incidence[j];
      const double* f = mesh.viscFlux + size_t(abs(id) - 1) * nv;
      for (unsigned k = 0; k < nv; ++k) r[k] -= id > 0 ? f[k] : -f[k];
    }
  }
  const double vol = volume[i];
  const double* v = prim + i * np;
  double ws[ns];
  double vt = Sources<dim>(*gas, v, opt.frozen, ws) * vol;
  if (opt.limitVT && isfinite(vt)) vt = fmin(1.e6, fmax(-1.e6, vt));
  for (unsigned s = 0; s < ns; ++s) r[s] -= ws[s] * vol;
  r[nv - 1] -= vt;
  if (opt.axisymmetric) AxisSource(i, *gas, opt, mesh, vol, state + i * nv, v, eve + i * ns, r);
  if (opt.dualOrder) {
    // Preserve the operation order of the optimized CPU residual. Form
    // 3 U^{n+1} + U^{n-1} with a single rounding before subtracting 4 U^n.
    // This also leaves uniform time histories exactly stationary.
    const double scale = (opt.dualOrder == 1 ? vol : .5 * vol) * (1. / opt.dt);
    for (unsigned k = 0; k < nv; ++k) {
      const size_t q = i * nv + k;
      const double delta = opt.dualOrder == 1 ? state[q] - stage.timeN[q]
                           : fma(-4., stage.timeN[q], fma(3., state[q], stage.timeNm1[q]));
      r[k] = fma(delta, scale, r[k]);
    }
  }
  for (size_t j = mesh.boundaryOffsets[i]; j < mesh.boundaryOffsets[i + 1]; ++j) {
    const auto& b = mesh.boundaries[j];
    if (b.thermal() || ((opt.viscous || opt.periodic) && b.exterior == Boundary::wall)) continue;
    if (b.exterior == Boundary::wall) {
      const double area = Area<dim>(b.normal);
      for (unsigned d = 0; d < dim; ++d) r[ns + d] += v[nv] * (b.normal[d] / area) * area;
    } else if (mesh.boundaryFlux) {
      for (unsigned k = 0; k < nv; ++k) r[k] += mesh.boundaryFlux[j * nv + k];
    } else {
      const double* ev = eve + i * ns;
      Exterior outside;
      const auto* ghost = ExteriorAt<ns, dim>(b, mesh, *gas, v, outside);
      double f[nv];
      AusmFlux<ns, dim>(b.normal, v, ghost ? ghost->prim : v, ev, ghost ? ghost->eve : ev, f);
      for (unsigned k = 0; k < nv; ++k) r[k] += f[k];
    }
  }
  if (opt.viscous) {
    for (int thermal = 0; thermal < 2; ++thermal) {
      for (size_t j = mesh.boundaryOffsets[i]; j < mesh.boundaryOffsets[i + 1]; ++j) {
        if (mesh.boundaries[j].thermal() != thermal) continue;
        const bool slip = mesh.boundaries[j].exterior == Boundary::slip;
        const auto* contribution = mesh.viscBoundaryFlux + j * nv;
        for (unsigned k = 0; k < nv; ++k) {
          if (thermal && k >= ns && k < ns + dim) {
            r[k] = 0.;
            if (stage.forcing) stage.forcing[i*nv+k] = 0.;
            stage.base[i * nv + k] = slip ? contribution[k] : 0.;
          } else {
            r[k] += contribution[k];
          }
        }
      }
    }
    // Space_Integration applies slip and symmetry after the strong BCs.
    if (!opt.periodic) for (size_t j = mesh.boundaryOffsets[i]; j < mesh.boundaryOffsets[i + 1]; ++j) {
      const auto& b = mesh.boundaries[j];
      if (b.exterior != Boundary::wall) continue;
      const double area = Area<dim>(b.normal);
      for (unsigned d = 0; d < dim; ++d) r[ns + d] += v[nv] * (b.normal[d] / area) * area;
    }
  }
  for (unsigned k = 0; k < nv; ++k) {
    if (stage.forcing) r[k] += stage.forcing[i*nv+k];
    if (stage.defectOnly) {
      residual[i*nv+k] = r[k];
      continue;
    }
    residual[i * nv + k] = opt.steps ? -r[k] : r[k];
    if (!opt.steps && !opt.periodic) {
      AdvanceValue<ns,nv>(i, k, state, r[k], stage, dt, vol, opt);
    }
  }
}

// Use a fixed two-stage tree on large partitions. The second stage reads
// partials in block order. Equal maxima always choose the first local point.
struct ResidualPart {
  double square, volumeSquare, maximum;
  unsigned long index;
};

template <unsigned nv, bool finish = false>
__global__ void Reduce(size_t n, const double* residual, const double* volume, const int* invalid, Stats* result,
                       ResidualPart* scratch) {
  const unsigned k = blockIdx.x, lane = threadIdx.x;
  __shared__ double sum[threads], perVol[threads], peak[threads];
  __shared__ unsigned long idx[threads];
  double a = 0, b = 0, m = 0;
  unsigned long at = 0;
  for (size_t i = blockIdx.y * threads + lane; i < n; i += size_t(gridDim.y) * threads) {
    if constexpr (finish) {
      const auto& part = scratch[k * n + i];
      a += part.square;
      b += part.volumeSquare;
      if (part.maximum > m || (part.maximum == m && part.index < at)) {
        m = part.maximum;
        at = part.index;
      }
    } else {
      const double r = fabs(residual[i * nv + k]);
      a += r * r;
      if (volume) {
        const double q = r / volume[i];
        b += q * q;
      }
      if (r > m) { m = r; at = i; }
    }
  }
  sum[lane] = a;
  perVol[lane] = b;
  peak[lane] = m;
  idx[lane] = at;
  for (unsigned width = threads / 2; width; width /= 2) {
    __syncthreads();
    if (lane < width) {
      const unsigned j = lane + width;
      sum[lane] += sum[j];
      perVol[lane] += perVol[j];
      if (peak[j] > peak[lane] || (peak[j] == peak[lane] && idx[j] < idx[lane])) {
        peak[lane] = peak[j];
        idx[lane] = idx[j];
      }
    }
  }
  if (!lane) {
    if (!finish && scratch) {
      scratch[k * gridDim.y + blockIdx.y] = {sum[0], perVol[0], peak[0], idx[0]};
      return;
    }
    if (k == 0 && *invalid) result->invalid = *invalid;
    result->squares[k] = sum[0];
    result->volumeSquares[k] = perVol[0];
    result->maximum[k] = peak[0];
    result->index[k] = idx[0];
  }
}

#include "nemo_jacobian.cuh"
#include "nemo_reconstruction.cuh"
#include "nemo_periodic_gradients.cuh"
#include "nemo_cfl.cuh"
#include "nemo_convection.cuh"
#include "nemo_viscous.cuh"
#include "nemo_implicit.cuh"
#include "nemo_loads.cuh"
#include "nemo_multigrid.cuh"

template <unsigned ns, unsigned dim>
class Flow final : public Device {
  static constexpr unsigned nv = ns + dim + 2, np = nv + 6;
  const size_t n, owned, ne;
  Options options;
#ifdef SU2_CUDA_MPP
  Buffer<MutationTable> mutation;
  Buffer<double> electronic, collisions;
#endif
  Buffer<Gas> gas;
  Buffer<Edge> edges;
  Buffer<size_t> offsets, boundaryOffsets;
  Buffer<int> incidence, neighbors, invalid;
  Buffer<double> coordinates, dt, gradients, limiter, limiterDistance, limiterComponents, wangRange, rangePartial;
  static unsigned RangeBlocks(size_t count) { return std::min<size_t>(256, (count+threads-1)/threads); }
  Buffer<unsigned char> hold, fallback;
  Buffer<Boundary> boundaries;
  Buffer<Exterior> exterior;
  Buffer<double> aux, boundaryFlux, boundaryJac, degree;
  Buffer<Transport> properties;
  Buffer<double> viscGrad, viscFlux, viscBFlux, viscBJac, axisValues, axisGrad;
  Buffer<double> volume, u, v, eve, flux, residual;
  Buffer<double> timeN, timeNm1, baseState, accumulated;
  const std::vector<double> rk;
  Buffer<Stats> stats, probeStats;
  Buffer<ResidualPart> residualParts;
  Buffer<unsigned char> savedHold;
  Buffer<double> savedPrimitive, savedLimiter, savedComponents;
  Buffer<double> localCfl, relaxation;
  Buffer<CflHistory> cflHistory;
  Buffer<CflRange> cflPartial;
  Buffer<SurfacePoint> surface;
  Buffer<SurfacePatch> patches;
  Buffer<SurfaceRange> ranges;
  Buffer<Load> partial, totals;
  Buffer<AnalysisPoint> analysisPoints;
  Buffer<SurfaceRange> analysisPatches, analysisRanges;
  Buffer<SurfaceIntegral> analysisPartial, analysisTotals;
  mutable Halo halo;
  Periodic periodic;
  std::unique_ptr<Implicit<ns, dim>> solver;
  std::unique_ptr<Multigrid> mg;
  bool firstStep = true, firstRecovery = true, limiterReady = false, resetPhysicalCfl = false;

  bool transferred = false;

  void Recover(bool updated = false, bool trial = false) {
    Primitive<ns, dim><<<(owned + threads - 1) / threads, threads>>>(owned, gas.data, u.data, v.data, eve.data, invalid.data,
        updated && (!firstRecovery || transferred) && !options.strict ? baseState.data : nullptr,
        trial ? probeStats.data : stats.data);
    transferred = false;
    halo.Points(u.data, nv);
    halo.Points(v.data, np);
    halo.Points(eve.data, ns);
    if (properties.data)
      Properties<<<(n + threads - 1) / threads, threads>>>(n, gas.data, v.data, dim, properties.data);
    Check(cudaGetLastError(), "primitive and transport recovery");
    if (firstRecovery) {
      int failed;
      invalid.Read(&failed);
      CheckState(failed);
      firstRecovery = false;
    }
  }

  static void CheckState(int failed) {
    if (failed == 2) throw std::runtime_error("CUDA NEMO: singular block preconditioner.");
    if (failed == 3) throw std::runtime_error("CUDA NEMO: Krylov breakdown or nonfinite true residual.");
    if (failed) throw std::runtime_error("CUDA NEMO: nonphysical state or failed Tve inversion.");
  }

 public:
  Flow(const Gas& g, const Mesh& mesh, const double* initial, const double* restartPrim, Options opts)
      : n(mesh.volume.size()), owned(mesh.owned), ne(mesh.edges.size()), options(opts),
#ifdef SU2_CUDA_MPP
        mutation(g.mutation ? 1 : 0),
        electronic(g.mutation ? size_t(g.mutation->ne) * (1+3*ns) : 0, g.mutation ? g.mutation->electronic : nullptr),
        collisions(g.mutation ? size_t(g.mutation->nc) * g.mutation->stride : 0, g.mutation ? g.mutation->collision : nullptr),
#endif
        gas(1), edges(mesh.edges),
        offsets(mesh.offsets), boundaryOffsets(mesh.boundaryOffsets), incidence(mesh.incidence),
        neighbors(mesh.neighbors), invalid(1), coordinates(mesh.coordinates), dt(opts.cfl ? n : 0),
        gradients(opts.gradient != Gradient::First || opts.viscous ? n * dim * np : 0),
        limiter(opts.gradient == Gradient::First ? 0 : n), limiterDistance(mesh.limiterDistance),
        limiterComponents(opts.outputLimiter ? owned * np : 0),
        wangRange(opts.limiter == Slope::Wang ? 2*np : 0),
        rangePartial(opts.limiter == Slope::Wang ? 2*np*RangeBlocks(owned) : 0),
        hold(opts.gradient == Gradient::First ? 0 : n),
        fallback(opts.gradient == Gradient::First ? 0 : 2 * ne),
        boundaries(mesh.boundaries), exterior(mesh.exterior),
        aux(opts.flux == Flux::Lax || opts.flux == Flux::PlusM ? n : 0),
        boundaryFlux(opts.flux == Flux::Ausm ? 0 : mesh.boundaries.size() * nv),
        boundaryJac(opts.flux == Flux::Ausm || !opts.steps ? 0 : mesh.boundaries.size() * nv * nv),
        degree((mesh.mpi.active || opts.periodic) && opts.flux == Flux::Lax ? n : 0, mesh.degree.empty() ? nullptr : mesh.degree.data()), properties(opts.viscous ? n : 0),
        viscGrad(opts.viscous && opts.gradient != Gradient::First && opts.gradient != opts.viscGradient ? n * np * dim : 0),
        viscFlux(opts.viscous ? ne * nv : 0), viscBFlux(opts.viscous ? mesh.boundaries.size() * nv : 0),
        viscBJac(opts.viscous && opts.steps ? mesh.boundaries.size() * nv * nv : 0),
        axisValues(opts.viscous && opts.axisymmetric ? n * 3 : 0), axisGrad(opts.viscous && opts.axisymmetric ? n * 6 : 0),
        volume(mesh.volume), u(n * nv, initial),
        v(n * np, restartPrim), eve(n * ns), flux(ne * nv), residual(n * nv),
        timeN(opts.dualOrder ? n * nv : 0, mesh.timeN), timeNm1(opts.dualOrder == 2 ? n * nv : 0, mesh.timeNm1),
        baseState(n * nv), accumulated(opts.classical ? n * nv : 0),
        rk(mesh.rk), stats(1), probeStats(opts.newton.enabled),
        residualParts(owned < 8192 ? 0 : nv * RangeBlocks(owned)),
        savedHold(opts.newton.enabled && hold.data ? n : 0), savedPrimitive(opts.newton.enabled ? n*np : 0),
        savedLimiter(opts.newton.enabled && limiter.data ? n : 0),
        savedComponents(opts.newton.enabled && limiterComponents.data ? owned*np : 0),
        localCfl(opts.adaptive ? owned : 0), relaxation(opts.adaptive && opts.steps ? owned : 0),
        cflHistory(opts.adaptive ? 1 : 0), cflPartial(opts.adaptive ? RangeBlocks(owned) : 0),
        surface(mesh.points), patches(mesh.patches), ranges(mesh.ranges),
        partial(mesh.patches.size()), totals(mesh.ranges.size()),
        analysisPoints(mesh.analysisPoints), analysisPatches(mesh.analysisPatches), analysisRanges(mesh.analysisRanges),
        analysisPartial(mesh.analysisPatches.size()), analysisTotals(mesh.analysisRanges.size()), halo(mesh.mpi), periodic(mesh, nv) {
    Gas snapshot = g;
#ifdef SU2_CUDA_MPP
    if (g.mutation) {
      MutationTable m = *g.mutation;
      m.electronic = electronic.data;
      m.collision = collisions.data;
      Check(cudaMemcpy(mutation.data, &m, sizeof(m), cudaMemcpyHostToDevice), "Mutation++ table");
      snapshot.mutation = mutation.data;
      std::printf("[CUDA_NEMO] Mutation++ RRHO species=%d reactions=%d partition_rows=%d collision_intervals=%d face_enthalpy=%s\n",
                  g.ns, g.nr, m.ne, m.nc, !opts.viscous ? "N/A" : m.referenceEnthalpy ? "REFERENCE" : "LOCAL");
    }
#else
    if (g.mutation) throw std::runtime_error("CUDA NEMO compiled without Mutation++.");
#endif
    Check(cudaMemcpy(gas.data, &snapshot, sizeof(Gas), cudaMemcpyHostToDevice), "gas table");
    if (mesh.mpi.active) {
      // Under periodic boundaries use the exact per-copy CPU neighbor
      // counts. Periodic increments are applied after the MPI halo exchange.
      if (degree.data && !opts.periodic) {
        PointDegree<<<(owned + threads - 1) / threads, threads>>>(owned, offsets.data, degree.data);
        halo.Points(degree.data, 1);
      }
      // Halo-only edges never contribute to an owned row.
      if (fallback.data) Check(cudaMemset(fallback.data, 1, fallback.bytes), "initialize ghost MUSCL sides");
      Check(cudaMemset(residual.data, 0, residual.bytes), "initialize ghost residuals");
      if (dt.data) Check(cudaMemset(dt.data, 0, dt.bytes), "initialize ghost time steps");
    }
    Check(cudaMemset(invalid.data, 0, sizeof(int)), "initialize status");
    if (hold.data) Check(cudaMemset(hold.data, 0, hold.bytes), "initialize MUSCL history");
    if (!restartPrim) Check(cudaMemset(v.data, 0, v.bytes), "initialize Tve");
    Check(cudaMemset(stats.data, 0, stats.bytes), "initial diagnostics");
    if (mesh.multigrid) {
      // Each FAS level already recovers at preprocessing. A constructor
      // recovery would change the finite-tolerance Tve Newton seed, even
      // before the first fine-to-coarse restriction has supplied the state.
      mg = std::make_unique<Multigrid>(mesh, n*nv);
      Check(cudaMemcpy(baseState.data, u.data, u.bytes, cudaMemcpyDeviceToDevice), "initial multigrid solution");
    } else {
      Recover();
    }
    if (opts.steps) solver = std::make_unique<Implicit<ns, dim>>(mesh, opts);
    if (g.kinetics.enabled)
      std::printf("[CUDA_NEMO] kinetics=TABLE_2T thermo=%s reactions=5 frozen=%s\n",
                  g.thermal.enabled ? "TABLE_2T" : "SU2_NATIVE", opts.frozen ? "YES" : "NO");
    if (opts.steps && g.mutation)
      std::printf("[CUDA_NEMO] Mutation++ implicit Jacobian: chemistry=%s energy_transfer=ON VT_limit=%s\n",
                  opts.frozen ? "FROZEN" : "ON", opts.limitVT ? "ON" : "OFF");
    int ordinal;
    char bus[32];
    Check(cudaGetDevice(&ordinal), "current device");
    Check(cudaDeviceGetPCIBusId(bus, sizeof(bus), ordinal), "PCI bus");
    constexpr const char* schemes[] = {"AUSM", "AUSMPLUSUP2", "AUSMPLUSM", "ROE", "MSW", "LAX-FRIEDRICH"};
    std::printf("[CUDA_NEMO] PCI=%s %s %s nodes=%zu edges=%zu dt=%.17g FP64 %s %s %uD\n",
                bus, g.mutation ? "MUTATIONPP" : ns == 1 ? "ARGON" : ns == 2 ? "N2" : ns == 5 ? "AIR-5" : "AIR-7", opts.frozen ? "frozen" : "reacting", n, ne, opts.dt,
                schemes[static_cast<unsigned>(opts.flux)], opts.steps ? "implicit" : "explicit", dim);
    if (opts.viscous || opts.axisymmetric) {
      size_t catalytic = 0, thermal = 0;
      for (const auto& b : mesh.boundaries) {
        catalytic += b.catalytic;
        thermal += b.exterior <= Boundary::isothermal;
      }
      std::printf("[CUDA_NEMO] viscous=%d axisymmetric=%d transport=%d thermal_vertices=%zu catalytic_vertices=%zu super=%d\n",
                  opts.viscous, opts.axisymmetric, int(g.transport.method), thermal, catalytic, opts.superCatalytic);
    }
    if (opts.cfl || hold.data)
      std::printf("[CUDA_NEMO] local_CFL=%.17g MUSCL=%s kappa=%.17g limiter_until=%lu\n", opts.cfl,
                  hold.data ? "YES" : "NO", opts.kappa, opts.limitIter);
  }

  Connectivity View() const {
    return {offsets.data, incidence.data, neighbors.data, boundaryOffsets.data, boundaries.data, exterior.data,
            boundaryFlux.data, boundaryJac.data, coordinates.data, viscGrad.data ? viscGrad.data : gradients.data,
            axisGrad.data, properties.data, viscFlux.data, viscBFlux.data, viscBJac.data, degree.data};
  }

  void PhysicalGradients() const {
    Gradients<ns, dim><<<(owned + threads - 1) / threads, threads>>>(owned, edges.data, View(), coordinates.data, periodic.Volumes(volume.data),
        v.data, options.viscGradient, viscGrad.data ? viscGrad.data : gradients.data, true);
    MergeGradients<ns, dim>(halo, periodic, edges.data, View(), v.data, options.viscGradient,
                            viscGrad.data ? viscGrad.data : gradients.data);
  }

  void Evaluate(unsigned long iteration, double ramp, unsigned step, Stage stage, bool initialTime, double* result,
                bool difference = false) {
    Connectivity mesh = View();
    if (difference) {
      mesh.boundaryJac = nullptr;
      mesh.viscBoundaryJac = nullptr;
    }
    auto* counts = difference ? probeStats.data : stats.data;
    const unsigned grid = (owned + threads - 1) / threads;
    const bool timeStep = dt.data && !step && !stage.defectOnly;
    if (timeStep || options.flux == Flux::Lax) {
      LocalTime<ns, dim><<<grid, threads>>>(owned, edges.data, mesh, volume.data, v.data, options, localCfl.data, timeStep ? dt.data : nullptr,
                                           options.flux == Flux::Lax ? aux.data : nullptr);
      if (timeStep) {
        const bool dualInterval = options.dualOrder && initialTime && !options.coarse && options.unsteadyCfl > 0.;
        TimeRange<<<1, threads>>>(owned, dt.data, stats.data, dualInterval ? localCfl.data : nullptr);
        if (options.unsteadyCfl > 0. && (!options.dualOrder || dualInterval)) {
          halo.Min(&stats.data->minDt, 1);
          if (options.dualOrder) {
            // Only the first physical step selects the dimensional dual-time interval.
            double minimum = 0.;
            Check(cudaMemcpy(&minimum, &stats.data->minDt, sizeof(double), cudaMemcpyDeviceToHost),
                  "dual-time interval");
            double maxCfl = options.cfl;
            if (localCfl.data) {
              // min_i(CFL_unst * min(dt) / CFL_i) agrees with SetTime_Step_impl.
              halo.Max(&stats.data->maxCfl, 1);
              Check(cudaMemcpy(&maxCfl, &stats.data->maxCfl, sizeof(double), cudaMemcpyDeviceToHost),
                    "maximum dual-time local CFL");
            }
            options.dt = options.unsteadyCfl * minimum / maxCfl;
          }
        }
        ApplyTimeStep<<<grid, threads>>>(owned, options, stats.data, dt.data);
      }
      Check(cudaPeekAtLastError(), "local pseudo-time step");
    }
    if (hold.data) {
      Gradients<ns, dim><<<grid, threads>>>(owned, edges.data, mesh, coordinates.data, periodic.Volumes(volume.data), v.data,
                                        options.gradient, gradients.data, options.viscous);
      MergeGradients<ns, dim>(halo, periodic, edges.data, mesh, v.data, options.gradient, gradients.data);
      halo.Points(gradients.data, np * dim);
      if (options.limiter != Slope::None && options.limiter != Slope::VanAlbada &&
          (iteration <= options.limitIter || !limiterReady)) {
        if (wangRange.data) {
          const unsigned blocks = RangeBlocks(owned);
          PrimitiveRange<np, false><<<dim3(blocks,np), threads>>>(owned, v.data, rangePartial.data);
          PrimitiveRange<np, true><<<dim3(1,np), threads>>>(blocks, rangePartial.data, wangRange.data);
          Check(cudaPeekAtLastError(), "Wang extrema");
          halo.Max(wangRange.data, 2*np);
        }
        if (periodic.count) {
          PeriodicExtrema<np><<<(periodic.count+threads-1)/threads,threads>>>(
              periodic.count, periodic.points.data, edges.data, mesh, v.data, periodic.local.data);
          periodic.Apply(halo, periodic.local.data, 2*np, PeriodicMerge::Bounds, true);
        }
        Limit<ns, dim><<<grid, threads>>>(owned, edges.data, mesh, coordinates.data, v.data, gradients.data, options,
            wangRange.data, limiterDistance.data, limiter.data, limiterComponents.data, periodic.index.data, periodic.local.data);
        periodic.Apply(halo, limiter.data, 1, PeriodicMerge::Minimum);
        if (limiterComponents.data) periodic.Apply(halo, limiterComponents.data, np, PeriodicMerge::Minimum);
        halo.Points(limiter.data, 1);
        limiterReady = true;
      }
      // Specialize both passes together. Keep the original kernels free of
      // extra register pressure and runtime branches when disabled.
      auto reconstruct = [&](auto positive) {
        Reconstruction<ns, dim, decltype(positive)::value> rec{coordinates.data, v.data, gradients.data, limiter.data,
                                                            options.limiter, ramp, options.kappa, fallback.data};
        FlagSides<ns, dim><<<grid, threads>>>(owned, edges.data, mesh, rec, hold.data, counts);
        halo.Sides(fallback.data);
        if (options.flux == Flux::Ausm)
          MusclFaces<ns, dim><<<(ne + threads - 1) / threads, threads>>>(
              ne, edges.data, gas.data, rec, eve.data, flux.data, solver && !difference ? solver->FaceBlocks() : nullptr, options.faceJac);
      };
      if (options.positivity) reconstruct(std::true_type{});
      else reconstruct(std::false_type{});
      Check(cudaGetLastError(), "MUSCL flux and Jacobian");
    } else if (options.flux == Flux::Ausm) {
      Ausm<ns, dim><<<(ne + threads - 1) / threads, threads>>>(ne, edges.data, v.data, eve.data, flux.data);
      Check(cudaGetLastError(), "AUSM");
    }
    if (options.flux != Flux::Ausm) {
      if (options.flux == Flux::PlusM)
        PressureSensor<ns, dim><<<grid, threads>>>(owned, edges.data, mesh, v.data, aux.data);
      if (options.periodic && options.flux == Flux::Lax) periodic.Apply(halo, aux.data, 1, PeriodicMerge::Add);
      if (aux.data) halo.Points(aux.data, 1);
      Reconstruction<ns, dim, false> rec{coordinates.data, v.data, gradients.data, limiter.data,
                                         options.limiter, ramp, options.kappa, fallback.data};
      OtherFaces<ns, dim><<<(ne + threads - 1) / threads, threads>>>(
          ne, edges.data, gas.data, options, mesh, rec, u.data, v.data, eve.data, aux.data, flux.data,
          solver && !difference ? solver->FaceBlocks() : nullptr);
      OtherBoundary<ns, dim><<<grid, threads>>>(owned, gas.data, options, mesh, u.data, v.data, eve.data, aux.data);
      Check(cudaGetLastError(), "convective flux and boundary Jacobian");
    }
    auto* jac = solver && !difference ? solver->FaceBlocks() : nullptr;
    if (jac && !hold.data && options.flux == Flux::Ausm)
      EdgeBlocks<ns, dim><<<(ne + threads - 1) / threads, threads>>>(ne, edges.data, jac, gas.data, v.data, eve.data);
    if (options.viscous) {
      if (!hold.data || viscGrad.data) {
        PhysicalGradients();
        halo.Points(viscGrad.data ? viscGrad.data : gradients.data, np * dim);
      }
      if constexpr (dim == 2) {
        if (options.axisymmetric) {
          AxisFields<<<(n + threads - 1) / threads, threads>>>(n, ns, mesh, v.data, axisValues.data);
          Gradients<ns, dim, true><<<grid, threads>>>(owned, edges.data, mesh, coordinates.data, periodic.Volumes(volume.data),
                                                     axisValues.data, options.viscGradient, axisGrad.data);
          MergeGradients<ns, dim, true>(halo, periodic, edges.data, mesh, axisValues.data, options.viscGradient, axisGrad.data);
        }
      }
      ViscousEdges<ns, dim><<<(ne + threads - 1) / threads, threads>>>(
          ne, edges.data, gas.data, options, mesh, v.data, eve.data, jac);
      ViscousBoundaries<ns, dim><<<grid, threads>>>(owned, gas.data, options, mesh, v.data, eve.data);
      Check(cudaGetLastError(), "viscous fluxes and wall constraints");
    }
    Advance<ns, dim><<<grid, threads>>>(
        owned, gas.data, options, mesh, volume.data, flux.data, v.data, eve.data, result, u.data, dt.data, stage);
    Check(cudaGetLastError(), "flow residual");
    if (options.periodic) {
      periodic.Apply(halo, result, nv, options.steps ? PeriodicMerge::Residual : PeriodicMerge::Add);
      PeriodicWallResidual<ns,dim><<<grid,threads>>>(owned,mesh,v.data,result,
          options.steps && !stage.defectOnly ? -1. : 1.);
      if (dt.data && !stage.defectOnly) periodic.Apply(halo, dt.data, 1, PeriodicMerge::Minimum);
      if (!stage.defectOnly && !options.steps)
        AdvancePeriodic<ns,nv><<<grid,threads>>>(owned,u.data,result,stage,dt.data,periodic.volume.data,options);
    }
  }

  void Integrate(unsigned long iteration, double ramp, unsigned step, Stage stage, bool initialTime) {
    Evaluate(iteration, ramp, step, stage, initialTime, residual.data);
    if (stage.defectOnly) return;
    if (solver) {
      auto trial = [&](double* out, double factor, bool check) {
        // The diagnostic b-J*dx is not a physical residual evaluation.
        // Preserve the Tve seed and MUSCL fallback memory across that probe.
        auto stash = [&](bool save) {
          auto copy = [&](auto& work, auto& backup) {
            if (work.data)
              Check(cudaMemcpyAsync(save ? backup.data : work.data,save ? work.data : backup.data,work.bytes,
                                    cudaMemcpyDeviceToDevice), "Newton trial checkpoint");
          };
          copy(v,savedPrimitive);
          copy(hold,savedHold);
          // A check on the LIMITER_ITER cutoff must not freeze different
          // coefficients for subsequent nonlinear iterations.
          if (limiterReady) {
            copy(limiter,savedLimiter);
            copy(limiterComponents,savedComponents);
          }
        };
        if (check) stash(true);
        Check(cudaMemsetAsync(probeStats.data,0,probeStats.bytes), "Newton trial counters");
        Recover(true,true);
        auto probe = stage;
        probe.defectOnly = true;
        probe.base = u.data;
        Evaluate(iteration, ramp*factor, 0, probe, false, out, true);
        if (check) stash(false);
      };
      solver->Solve(halo, periodic, View(), edges.data, gas.data, options, volume.data, dt.data, u.data, v.data, eve.data,
                    residual.data, stats.data, invalid.data, stage.base, relaxation.data, trial);
      if (solver->ResetAfterStartup() && localCfl.data)
        ResetCfl<<<(owned + threads-1)/threads, threads>>>(owned, options.cfl, localCfl.data, cflHistory.data);
    }
    if (options.periodic && options.steps) periodic.Apply(halo, u.data, nv, PeriodicMerge::Solution);
    if (!mg) Recover(true);
  }

  void Defect(unsigned long iteration, double ramp, bool withForcing) {
    Recover(true);
    Stage stage{timeN.data, timeNm1.data, baseState.data, nullptr, 0., 0., false,
                withForcing ? mg->forcing.data : nullptr, true};
    Integrate(iteration, ramp, 0, stage, false);
  }

  void Restrict(Device& next, double factor, unsigned long iteration, double ramp, double physicalDt) override {
    auto& coarse = static_cast<Flow&>(next);
    auto& map = *coarse.mg;
    const unsigned blocks = (coarse.owned + threads-1)/threads;
    Defect(iteration, ramp, true);
    RestrictSolution<ns,dim,false><<<blocks,threads>>>(coarse.owned, map.offsets.data, map.children.data,
        coarse.View(), coarse.volume.data, volume.data, u.data, nullptr, coarse.u.data);
    if (options.dualOrder) coarse.options.dt = physicalDt;
    coarse.transferred = true;
    coarse.Defect(iteration, ramp, false);
    CoarseForcing<ns,dim><<<blocks,threads>>>(coarse.owned, map.offsets.data, map.children.data, coarse.View(),
                                             residual.data, coarse.residual.data, factor, map.forcing.data);
    Check(cudaGetLastError(), "multigrid restriction and coarse forcing");
  }

  double Prolong(Device& next, double damping, unsigned smooth, double coeff, bool startup, bool report) override {
    auto& coarse = static_cast<Flow&>(next);
    auto& map = *coarse.mg;
    const unsigned blocks = (coarse.owned + threads-1)/threads;
    if (startup) {
      Inject<ns,dim><<<blocks,threads>>>(coarse.owned, map.offsets.data, map.children.data, coarse.u.data,
                                        View(), true, u.data);
      Check(cudaGetLastError(), "full multigrid solution transfer");
      // The injected solution is an update, even on this level's first
      // sweep. Its pre-transfer Solution_Old is available in baseState.
      transferred = true;
      halo.Points(u.data, nv);
      return 0.;
    }
    // The previous coarse state may still be needed if the next restriction
    // produces an inadmissible wall state. Store the correction in the consumed
    // coarse residual instead. The next Defect reassembles that residual.
    RestrictSolution<ns,dim,true><<<blocks,threads>>>(coarse.owned, map.offsets.data, map.children.data,
        coarse.View(), coarse.volume.data, volume.data, u.data, coarse.u.data, coarse.residual.data);
    Inject<ns,dim><<<blocks,threads>>>(coarse.owned, map.offsets.data, map.children.data, coarse.residual.data,
                                      View(), false, residual.data);
    halo.Points(residual.data, nv);
    double sum = 0.;
    if (smooth) {
      Check(cudaMemcpyAsync(mg->original.data, residual.data, residual.bytes, cudaMemcpyDeviceToDevice),
            "multigrid initial correction");
      for (unsigned j = 0; j < smooth; ++j) {
        SmoothCorrection<nv><<<(owned+threads-1)/threads,threads>>>(owned, View(), edges.data, mg->original.data,
                                                                     residual.data, coeff, mg->scratch.data);
        std::swap(residual.data, mg->scratch.data);
        halo.Points(residual.data, nv);
      }
      if (report) {
        CorrectionNorm<<<1,threads>>>(owned*nv, residual.data, mg->norm.data);
        halo.Sum(mg->norm.data, 1);
        mg->norm.Read(&sum);
      }
    }
    ApplyCorrection<<<(owned*nv+threads-1)/threads,threads>>>(owned*nv, residual.data, damping, u.data);
    Check(cudaGetLastError(), "multigrid correction");
    halo.Points(u.data, nv);
    return sum;
  }

  Stats FinishCycle(unsigned long iteration, bool adapt) override {
    if (adapt) UpdateCfl(iteration);
    // Match the CPU's final mesh-zero Preprocessing(Output=true). The last
    // smoother's count may belong to a different level or an earlier sweep.
    Check(cudaMemsetAsync(&stats.data->restored, 0, sizeof(unsigned)), "reset final recovery count");
    Recover(true);
    Stats host{};
    Check(cudaMemcpyAsync(&stats.data->invalid, invalid.data, sizeof(int), cudaMemcpyDeviceToDevice),
          "multigrid primitive state");
    stats.Read(&host);
    CheckState(host.invalid);
    return host;
  }


  // SetCoarseGridCFL overwrites each coarse point with the level target
  // before CSolver::AdaptCFLNumber applies that level's linear convergence
  // and point relaxation. Only the fine level tracks nonlinear history.
  void AdaptCoarseCfl(unsigned long iteration, double base, double scale) override {
    if (firstStep) return;
    DecideCfl<<<1,1>>>(options, nv, iteration, cflHistory.data, stats.data);
    AdaptCfl<false><<<RangeBlocks(owned), threads>>>(owned, options, cflHistory.data, relaxation.data,
                                                     localCfl.data, nullptr, nullptr, base, scale);
    Check(cudaGetLastError(), "adaptive coarse CFL");
  }

  void UpdateCfl(unsigned long iteration) {
    Check(cudaMemcpyAsync(cflHistory.data->squares, stats.data->squares, nv*sizeof(double), cudaMemcpyDeviceToDevice),
          "CFL residuals");
    halo.Sum(cflHistory.data->squares, nv);
    DecideCfl<<<1,1>>>(options, nv, iteration, cflHistory.data, stats.data);
    const unsigned blocks = RangeBlocks(owned);
    AdaptCfl<false><<<blocks, threads>>>(owned, options, cflHistory.data, relaxation.data, localCfl.data,
                                         cflPartial.data, stats.data);
    AdaptCfl<true><<<1, threads>>>(blocks, options, cflHistory.data, relaxation.data, localCfl.data,
                                     cflPartial.data, stats.data);
    Check(cudaGetLastError(), "adaptive CFL");
  }

  void ShiftPhysicalTime() override {
    if (!options.dualOrder) return;
    if (timeNm1.data) std::swap(timeNm1.data, timeN.data);
    Check(cudaMemcpyAsync(timeN.data, u.data, u.bytes, cudaMemcpyDeviceToDevice), "shift physical solution");
    resetPhysicalCfl = true;
  }

  Stats Step(unsigned long iteration, double ramp, bool initialTime, int rkStep, double cfl, bool startup) override {
    // Standalone single-level runs advance all stages. For MG the native
    // driver decides on early exit after stage zero of each sweep.
    if (rkStep >= 0) options.cfl = cfl;
    if (rkStep <= 0) {
      Check(cudaMemsetAsync(stats.data, 0, stats.bytes), "clear step diagnostics");
      if (localCfl.data && (firstStep || resetPhysicalCfl || startup))
        ResetCfl<<<(owned + threads-1)/threads, threads>>>(owned, options.cfl, localCfl.data, cflHistory.data);
      resetPhysicalCfl = false;
    }
    if (!firstStep || mg) Recover(true);
    firstStep = false;
    if (rkStep <= 0) {
      Check(cudaMemcpyAsync(baseState.data, u.data, u.bytes, cudaMemcpyDeviceToDevice), "save Solution_Old");
      if (accumulated.data)
        Check(cudaMemcpyAsync(accumulated.data, u.data, u.bytes, cudaMemcpyDeviceToDevice), "RK accumulator");
    }
    constexpr double fraction[4] = {0.5, 0.5, 1., 1.}, weights[4] = {1./6., 1./3., 1./3., 1./6.};
    const unsigned stages = options.classical ? 4 : rk.empty() ? 1 : rk.size();
    const unsigned first = rkStep < 0 ? 0 : unsigned(rkStep);
    if (first >= stages) throw std::runtime_error("Invalid CUDA NEMO Runge-Kutta stage.");
    for (unsigned step = first; step < (rkStep < 0 ? stages : first + 1); ++step) {
      const double alpha = options.classical ? fraction[step] : rk.empty() ? 1. : rk[step];
      Stage stage{timeN.data, timeNm1.data, baseState.data, accumulated.data, alpha,
                  options.classical ? weights[step] : 0., step + 1 == stages,
                  mg ? mg->forcing.data : nullptr, false};
      Integrate(iteration, ramp, step, stage, initialTime);
    }
    const double* effectiveVolume = options.residualPerVolume ? periodic.Volumes(volume.data) : nullptr;
    const unsigned parts = residualParts.data ? RangeBlocks(owned) : 1;
    Reduce<nv><<<dim3(nv, parts), threads>>>(owned, residual.data, effectiveVolume, invalid.data, stats.data,
                                             residualParts.data);
    if (residualParts.data)
      Reduce<nv, true><<<nv, threads>>>(parts, nullptr, nullptr, invalid.data, stats.data, residualParts.data);
    Check(cudaGetLastError(), "residual reduction");
    if (options.adaptive && rkStep < 0) UpdateCfl(iteration);
    Stats host{};
    stats.Read(&host);
    CheckState(host.invalid);
    if (options.unsteadyCfl > 0.) {
      host.physicalDt = options.dualOrder ? options.dt : host.minDt;
      if (!options.dualOrder) host.maxDt = host.minDt;
    }
    return host;
  }

  void Analyze(double gasConstant, double gamma, bool massWeight, SurfaceIntegral* sums) const override {
    if (!analysisTotals.data) return;
    if (analysisPartial.data)
      AnalyzePatches<<<analysisPartial.bytes / sizeof(SurfaceIntegral), threads>>>(
          analysisPatches.data, analysisPoints.data, v.data, ns, dim, gasConstant, gamma, massWeight, analysisPartial.data);
    SurfaceTotals<<<analysisTotals.bytes / sizeof(SurfaceIntegral), threads>>>(
        analysisRanges.data, analysisPartial.data, analysisTotals.data);
    Check(cudaGetLastError(), "NEMO surface analysis");
    analysisTotals.Read(sums);
  }

  void Monitor(double pressure, double factor, double length, Load* loads) const override {
    if (!totals.data) return;
    if (options.viscous) PhysicalGradients();
    if (partial.data)
      SurfaceLoads<ns, dim><<<partial.bytes / sizeof(Load), threads>>>(
          gas.data, patches.data, surface.data, View(), v.data, eve.data, pressure, factor, length,
          options.axisymmetric, options.massFractionGradient, partial.data);
    SurfaceTotals<<<totals.bytes / sizeof(Load), threads>>>(ranges.data, partial.data, totals.data);
    Check(cudaGetLastError(), "surface load reduction");
    totals.Read(loads);
  }

  void Download(double* state, double* prim, double* res, double* localDt, double* cfl, Transport* transport,
                double* grad, double* wallEve, double* factors) const override {
    if (limiterComponents.data && limiterReady) limiterComponents.Read(factors);
    if (dt.data) dt.Read(localDt);
    if (localCfl.data) localCfl.Read(cfl);
    u.Read(state);
    if (options.viscous) {
      PhysicalGradients();
      properties.Read(transport);
      if (wallEve) eve.Read(wallEve);
      (viscGrad.data ? viscGrad : gradients).Read(grad);
      Check(cudaMemcpy2D(prim, (np + 2) * sizeof(double), v.data, np * sizeof(double), np * sizeof(double), n,
                         cudaMemcpyDeviceToHost), "viscous primitive output");
    } else {
      v.Read(prim);
    }
    residual.Read(res);
  }
};
}  // namespace

std::unique_ptr<Device> CreateDevice(const Gas& gas, const Mesh& mesh, const double* state,
                                     const double* restartPrim, Options opts) {
  if (gas.ns == 1 && opts.dim == 2) return std::make_unique<Flow<1, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 1 && opts.dim == 3) return std::make_unique<Flow<1, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 2 && opts.dim == 2) return std::make_unique<Flow<2, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 2 && opts.dim == 3) return std::make_unique<Flow<2, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 5 && opts.dim == 2) return std::make_unique<Flow<5, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 5 && opts.dim == 3) return std::make_unique<Flow<5, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 7 && opts.dim == 2) return std::make_unique<Flow<7, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 7 && opts.dim == 3) return std::make_unique<Flow<7, 3>>(gas, mesh, state, restartPrim, opts);
#ifdef SU2_CUDA_MPP
  if (gas.ns == 3 && opts.dim == 2) return std::make_unique<Flow<3, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 3 && opts.dim == 3) return std::make_unique<Flow<3, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 4 && opts.dim == 2) return std::make_unique<Flow<4, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 4 && opts.dim == 3) return std::make_unique<Flow<4, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 6 && opts.dim == 2) return std::make_unique<Flow<6, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 6 && opts.dim == 3) return std::make_unique<Flow<6, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 8 && opts.dim == 2) return std::make_unique<Flow<8, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 8 && opts.dim == 3) return std::make_unique<Flow<8, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 9 && opts.dim == 2) return std::make_unique<Flow<9, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 9 && opts.dim == 3) return std::make_unique<Flow<9, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 10 && opts.dim == 2) return std::make_unique<Flow<10, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 10 && opts.dim == 3) return std::make_unique<Flow<10, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 11 && opts.dim == 2) return std::make_unique<Flow<11, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 11 && opts.dim == 3) return std::make_unique<Flow<11, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 12 && opts.dim == 2) return std::make_unique<Flow<12, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 12 && opts.dim == 3) return std::make_unique<Flow<12, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 13 && opts.dim == 2) return std::make_unique<Flow<13, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 13 && opts.dim == 3) return std::make_unique<Flow<13, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 14 && opts.dim == 2) return std::make_unique<Flow<14, 2>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 14 && opts.dim == 3) return std::make_unique<Flow<14, 3>>(gas, mesh, state, restartPrim, opts);
  if (gas.ns == 15 && opts.dim == 2) return std::make_unique<Flow<15, 2>>(gas, mesh, state, restartPrim, opts);
#endif
  throw std::runtime_error("Unsupported CUDA NEMO state layout.");
}
}  // namespace su2gpu::nemo
