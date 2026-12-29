/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Match CSolver::PERIODIC_PRIM_LS: exchange the normal equations, not the
// resulting gradients. A neighbor on the interface is already present on
// the other side and must not be sent a second time.
template <unsigned np, unsigned dim>
__global__ void PeriodicNormalEquations(size_t count, const unsigned* points, const unsigned char* mask,
                                        const Edge* edges, Connectivity mesh, const double* field, bool weighted,
                                        double* local, double* outgoing) {
  const size_t a = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (a >= count) return;
  const size_t i = points[a];
  constexpr unsigned width = (np + dim)*dim;
  double* lhs = local + a*width;
  double* rhs = outgoing + a*width;
  for (unsigned l = 0; l < width; ++l) lhs[l] = rhs[l] = 0.;
  for (size_t k = mesh.offsets[i]; k < mesh.offsets[i+1]; ++k) {
    const int id = mesh.neighbors[k];
    const auto& edge = edges[abs(id) - 1];
    const size_t j = id > 0 ? edge.right : edge.left;
    double dx[dim], norm = 0.;
    for (unsigned d = 0; d < dim; ++d) {
      dx[d] = mesh.xyz[j*dim+d] - mesh.xyz[i*dim+d];
      norm += dx[d]*dx[d];
    }
    if (weighted && !(norm > 0.)) continue;
    const double weight = weighted ? 1./norm : 1.;
    for (unsigned l = 0; l < np + dim; ++l) {
      const double delta = l < np ? (field[j*np+l] - field[i*np+l])*weight : dx[l-np]*weight;
      for (unsigned d = 0; d < dim; ++d) {
        const double z = dx[d] * delta;
        lhs[l*dim+d] += z;
        if (!mask[j]) rhs[l*dim+d] += z;
      }
    }
  }
}

template <unsigned ns, unsigned dim, bool auxiliary>
__global__ void FinishPeriodicLS(size_t count, const unsigned* points, Connectivity mesh,
                                 const double* equations, double* gradients) {
  const size_t a = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (a >= count) return;
  constexpr unsigned np = auxiliary ? 3 : ns + dim + 8;
  const size_t i = points[a];
  const auto* row = equations + a*(np + dim)*dim;
  double g[np*dim], m[dim][dim];
  for (unsigned j = 0; j < np*dim; ++j) g[j] = row[j];
  for (unsigned j = 0; j < dim; ++j)
    for (unsigned k = 0; k < dim; ++k) m[j][k] = row[(np+j)*dim+k];
  SolveGradient<np,dim>(m, g);
  CorrectBoundaryGradient<ns,dim,auxiliary>(mesh, i, g);
  for (unsigned j = 0; j < np*dim; ++j) gradients[i*np*dim+j] = g[j];
}

template <unsigned ns, unsigned dim, bool auxiliary = false>
void MergeGradients(Halo& halo, const Periodic& periodic, const Edge* edges, Connectivity mesh, const double* field,
                    Gradient mode, double* gradients) {
  if (!periodic.count) return;
  constexpr unsigned np = auxiliary ? 3 : ns + dim + 8;
  if (mode == Gradient::GreenGauss) {
    periodic.Apply(halo, gradients, np*dim, PeriodicMerge::Add);
    return;
  }
  const auto grid = (periodic.count + threads - 1) / threads;
  PeriodicNormalEquations<np,dim><<<grid,threads>>>(periodic.count, periodic.points.data, periodic.mask.data,
      edges, mesh, field, mode == Gradient::Weighted, periodic.local.data, periodic.outgoing.data);
  periodic.Apply(halo, periodic.local.data, (np+dim)*dim, PeriodicMerge::Add, true, periodic.outgoing.data);
  FinishPeriodicLS<ns,dim,auxiliary><<<grid,threads>>>(periodic.count, periodic.points.data, mesh, periodic.local.data, gradients);
}

// Translation preserves velocity components. Merge neighborhood extrema
// before computing the slope, and take the more restrictive limiter after it.
template <unsigned np>
__global__ void PeriodicExtrema(size_t count, const unsigned* points, const Edge* edges, Connectivity mesh,
                                const double* field, double* extrema) {
  const size_t a = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (a >= count) return;
  const size_t i = points[a];
  for (unsigned k = 0; k < np; ++k) {
    double low = field[i*np+k], high = low;
    for (size_t q = mesh.offsets[i]; q < mesh.offsets[i+1]; ++q) {
      const int id = mesh.neighbors[q];
      const auto& edge = edges[abs(id)-1];
      const size_t j = id > 0 ? edge.right : edge.left;
      low = fmin(low, field[j*np+k]);
      high = fmax(high, field[j*np+k]);
    }
    extrema[2*(a*np+k)] = low;
    extrema[2*(a*np+k)+1] = high;
  }
}
