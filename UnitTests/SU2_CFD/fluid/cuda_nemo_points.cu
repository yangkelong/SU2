/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#include <cuda_runtime.h>
#include <cfloat>
#include <stdexcept>
#include "cuda_nemo_points.hpp"
#include "../../../SU2_CFD/include/numerics/NEMO/NEMO_species_limiter.hpp"
#include "../../../SU2_CFD/include/fluid/cuda/NEMOTransport.cuh"

namespace su2gpu::nemo::test {
namespace {
#include "../../../SU2_CFD/src/solvers/nemo_connectivity.cuh"
#include "../../../SU2_CFD/src/solvers/nemo_reconstruction.cuh"
#include "../../../SU2_CFD/src/solvers/nemo_diffusion.cuh"

struct Stencil {
  const size_t* offsets;
  const int* neighbors;
};

template <unsigned dim>
__global__ void AtEdges(const Options opts, LimiterStencil* s) {
  const unsigned e = blockDim.x * blockIdx.x + threadIdx.x;
  if (e >= s->m) return;
  const Reconstruction<5, dim, false> r{s->x, s->v, s->grad, s->minimum, opts.limiter, .625, opts.kappa, nullptr};
  s->edge[e] = r.Factor(s->edges[e].left, s->edges[e].right);
}

template <unsigned dim>
void LaunchLimiter(Options opts, LimiterStencil* s) {
  const bool distance = opts.limiter == Slope::Wall || opts.limiter == Slope::Sharp;
  if (opts.limiter != Slope::None && opts.limiter != Slope::VanAlbada)
    Limit<5, dim><<<(s->n + 31)/32, 32>>>(s->n, s->edges, Stencil{s->offsets, s->neighbors}, s->x, s->v, s->grad,
        opts, s->range, distance ? s->distance : nullptr, s->minimum, s->component, s->periodic, s->bounds);
  AtEdges<dim><<<(s->m + 31)/32, 32>>>(opts, s);
}

__global__ void EvaluatePoints(const Gas* table, bool frozen, int count, Point* points,
                               double* jacobian, double vtLimit) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= count) return;
  auto& p = points[i];
  p.valid = ConsToPrim<3>(*table, p.u, p.v, p.eve);
  if (p.valid && table->transport.method != TransportTable::Method::None)
    p.transport = TransportProperties(*table, p.v, 3);
  if (p.valid) p.omega = Sources<3>(*table, p.v, frozen, p.ws);
#ifdef SU2_CUDA_MPP
  if (p.valid && jacobian) {
    const int nv = table->ns + 5;
    rrho::SourceJacobian(*table, 3, p.v, p.eve, frozen, jacobian + i*nv*nv, vtLimit);
  }
#endif
}

void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

void Evaluate(const Gas& table, bool frozen, int count, Point* points,
              double* jacobian, double vtLimit) {
  Gas* g = nullptr;
#ifdef SU2_CUDA_MPP
  MutationTable* m = nullptr;
  double *electronic = nullptr, *collision = nullptr;
#endif
  Point* p = nullptr;
  double* j = nullptr;
  const size_t jacBytes = count * (table.ns + 5) * (table.ns + 5) * sizeof(double);
  const auto bytes = count * sizeof(Point);
  auto release = [&] {
    if (j) cudaFree(j);
    cudaFree(p);
    cudaFree(g);
#ifdef SU2_CUDA_MPP
    cudaFree(m);
    cudaFree(electronic);
    cudaFree(collision);
#endif
  };
  try {
    Check(cudaMalloc(&g, sizeof(Gas)));
    Check(cudaMalloc(&p, bytes));
    Gas snapshot = table;
#ifdef SU2_CUDA_MPP
    if (table.mutation) {
      MutationTable a = *table.mutation;
      auto upload = [](double*& dst, const double* src, size_t n) {
        if (n) {
          Check(cudaMalloc(&dst, n*sizeof(double)));
          Check(cudaMemcpy(dst, src, n*sizeof(double), cudaMemcpyHostToDevice));
        }
      };
      upload(electronic, a.electronic, a.ne*(1+3*table.ns));
      upload(collision, a.collision, a.nc*a.stride);
      a.electronic = electronic;
      a.collision = collision;
      Check(cudaMalloc(&m, sizeof(a)));
      Check(cudaMemcpy(m, &a, sizeof(a), cudaMemcpyHostToDevice));
      snapshot.mutation = m;
    }
#else
    if (table.mutation) throw std::runtime_error("Missing Mutation++ test kernels.");
#endif
    Check(cudaMemcpy(g, &snapshot, sizeof(Gas), cudaMemcpyHostToDevice));
    Check(cudaMemcpy(p, points, bytes, cudaMemcpyHostToDevice));
    if (jacobian) {
      if (!table.mutation) throw std::runtime_error("Expected a Mutation++ test mixture.");
      Check(cudaMalloc(&j, jacBytes));
      Check(cudaMemset(j, 0, jacBytes));
    }
    EvaluatePoints<<<(count + 63) / 64, 64>>>(g, frozen, count, p, j, vtLimit);
    Check(cudaGetLastError());
    Check(cudaMemcpy(points, p, bytes, cudaMemcpyDeviceToHost));
    if (j) Check(cudaMemcpy(jacobian, j, jacBytes, cudaMemcpyDeviceToHost));
  } catch (...) {
    release();
    throw;
  }
  release();
}

void EvaluateLimiter(const Options& opts, LimiterStencil& sample) {
  LimiterStencil* buffer = nullptr;
  Check(cudaMalloc(&buffer, sizeof(sample)));
  try {
    Check(cudaMemcpy(buffer, &sample, sizeof(sample), cudaMemcpyHostToDevice));
    if (opts.dim == 2) LaunchLimiter<2>(opts, buffer);
    else LaunchLimiter<3>(opts, buffer);
    Check(cudaGetLastError());
    Check(cudaMemcpy(&sample, buffer, sizeof(sample), cudaMemcpyDeviceToHost));
  } catch (...) {
    cudaFree(buffer);
    throw;
  }
  Check(cudaFree(buffer));
}

namespace {
struct DiffusionStencil {
  Gas gas;
  Edge edges[8];
  size_t offsets[3], boundaryOffsets[3];
  int ids[8];
  double v[10][12], x[10][2], volume[2], grad[2][24];
  DiffusionResult result;
};

__global__ void EvaluateFlux(DiffusionStencil* s, bool direct, bool corrected) {
  const double normal[2] = {1., .5}, dx[2] = {1., 0.}, e[2] = {15000., 5000.};
  const double dt[6] = {0., 0., 0., 0., 1., 0.}, dv[6] = {0., 0., 0., 0., 0., 1.};
  Transport z{};
  z.diff[0] = .01;
  z.diff[1] = .02;
  DiffusionFace face{};
  auto& out = s->result;
  out.densityY = s->grad[0][15];
  out.speciesY = s->grad[0][1];
  DiffusionFlux(s->gas, 2, 2, direct, normal, corrected ? dx : nullptr, 1., s->v[0], s->v[1],
                e, e, z, z, s->grad[0], s->grad[1], face, out.flux);
  double jac[36]{};
  SubtractDiffusionJac(s->gas, 2, true, face, s->v[0], s->v[1], dt, dv, out.flux, jac);
  out.temperatureBlock = jac[4 * 6 + 4];
}
}  // namespace

DiffusionResult EvaluateDiffusion(Gradient method, bool direct, bool corrected) {
  DiffusionStencil host{};
  host.gas.ns = 2;
  host.gas.ru = 8314.;
  host.offsets[1] = 4;
  host.offsets[2] = 8;
  for (unsigned i = 0; i < 2; ++i) {
    auto& sp = host.gas.species[i];
    sp.mass = i ? 32. : 28.;
    sp.cvTR = i ? 600. : 740.;
    sp.levels = 1;
    sp.degeneracy[0] = 1;
    host.volume[i] = 1.;
    host.x[i][0] = i;
    // A parallelogram stencil with dual face area vector (1, .5).
    for (unsigned k = 0; k < 4; ++k) {
      const unsigned j = 4*i + k, p = j + 2;
      const double sign = k%2 ? -1. : 1.;
      host.x[p][0] = i + sign * (k < 2 ? 1. : -.5);
      host.x[p][1] = k < 2 ? 0. : sign;
      host.ids[j] = j + 1;
      host.edges[j] = {i, p, {k < 2 ? sign : 0., k < 2 ? .5*sign : sign, 0.}};
    }
  }
  for (unsigned i = 0; i < 10; ++i) {
    const double rho = 2. + .2*host.x[i][1], y = .25 + .02*host.x[i][0] + .1*host.x[i][1];
    auto* v = host.v[i];
    v[0] = rho * y;
    v[1] = rho * (1. - y);
    v[2] = 3000.;
    v[3] = 2000.;
    v[7] = rho;
  }
  DiffusionStencil* s = nullptr;
  Check(cudaMalloc(&s, sizeof(host)));
  try {
    Check(cudaMemcpy(s, &host, sizeof(host), cudaMemcpyHostToDevice));
    Connectivity mesh{};
    mesh.offsets = s->offsets;
    mesh.neighbors = s->ids;
    mesh.boundaryOffsets = s->boundaryOffsets;
    Gradients<2, 2><<<1, 32>>>(2, s->edges, mesh, &s->x[0][0], s->volume, &s->v[0][0], method, &s->grad[0][0], true);
    Check(cudaGetLastError());
    EvaluateFlux<<<1, 1>>>(s, direct, corrected);
    Check(cudaGetLastError());
    Check(cudaMemcpy(&host.result, &s->result, sizeof(host.result), cudaMemcpyDeviceToHost));
  } catch (...) {
    cudaFree(s);
    throw;
  }
  Check(cudaFree(s));
  return host.result;
}
}  // namespace su2gpu::nemo::test
