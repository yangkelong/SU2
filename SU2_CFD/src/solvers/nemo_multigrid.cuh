/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Full-approximation scheme. SU2 owns agglomeration and the cycle policy.
// Each parent visits its children in geometry order. Every fine owned
// point has one parent, so neither transfer needs an atomic update.
struct Multigrid {
  Buffer<size_t> offsets;
  Buffer<unsigned> children;
  Buffer<double> forcing, original, scratch, norm;

  Multigrid(const Mesh& mesh, size_t length)
      : offsets(mesh.childOffsets), children(mesh.children),
        forcing(mesh.childOffsets.empty() ? 0 : length), original(mesh.smoothing ? length : 0),
        scratch(mesh.smoothing ? length : 0), norm(mesh.smoothing ? 1 : 0) {
    if (forcing.data) Check(cudaMemset(forcing.data, 0, forcing.bytes), "initial FAS forcing");
  }
};

__device__ inline bool ViscousWall(const Connectivity& mesh, size_t i) {
  for (size_t j = mesh.boundaryOffsets[i]; j < mesh.boundaryOffsets[i+1]; ++j)
    if (mesh.boundaries[j].thermal()) return true;
  return false;
}

// The velocity primitive starts at ns+2, but the momentum in the stored
// conservative state starts at ns. Use the latter for both transfer paths.
// The historical CPU index is only used in an explicit compatibility run.
template <unsigned dim>
__device__ inline void ProjectEulerWall(const Connectivity& mesh, size_t i, double* value) {
  for (size_t j = mesh.boundaryOffsets[i]; j < mesh.boundaryOffsets[i+1]; ++j) {
    const auto& bc = mesh.boundaries[j];
    if (!bc.projection) continue;
    double component = 0.;
    for (unsigned d = 0; d < dim; ++d) component += value[bc.projection+d]*bc.correction[d];
    for (unsigned d = 0; d < dim; ++d) value[bc.projection+d] -= component*bc.correction[d];
  }
}

template <unsigned ns, unsigned dim, bool correction>
__global__ void RestrictSolution(size_t n, const size_t* offsets, const unsigned* children, Connectivity mesh,
                                 const double* coarseVolume, const double* fineVolume, const double* fine,
                                 const double* coarse, double* out) {
  constexpr unsigned nv = ns + dim + 2;
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= n) return;
  double value[nv]{};
  const double inv = 1./coarseVolume[i];
  for (size_t p = offsets[i]; p < offsets[i+1]; ++p) {
    const size_t j = children[p];
    const double weight = correction ? -fineVolume[j]/coarseVolume[i] : fineVolume[j]*inv;
    for (unsigned k = 0; k < nv; ++k) value[k] += weight*fine[j*nv+k];
  }
  const bool wall = ViscousWall(mesh, i);
  for (unsigned k = 0; k < nv; ++k) {
    if (correction) value[k] += coarse[i*nv+k];
    if (wall && !correction && k >= ns && k < ns+dim) value[k] = 0.;
  }
  ProjectEulerWall<dim>(mesh, i, value);
  for (unsigned k = 0; k < nv; ++k)
    out[i*nv+k] = wall && correction && k >= ns && k < ns+dim ? 0. : value[k];
}

// P_H = I_h^H (P_h + F_h(u_h)) - F_H(I_h^H u_h).
template <unsigned ns, unsigned dim>
__global__ void CoarseForcing(size_t n, const size_t* offsets, const unsigned* children, Connectivity mesh,
                              const double* fine, const double* coarse, double factor, double* forcing) {
  constexpr unsigned nv = ns + dim + 2;
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= n) return;
  double value[nv]{};
  for (size_t p = offsets[i]; p < offsets[i+1]; ++p) {
    const size_t j = children[p];
    for (unsigned k = 0; k < nv; ++k) value[k] += factor*fine[j*nv+k];
  }
  const bool wall = ViscousWall(mesh, i);
  for (unsigned k = 0; k < nv; ++k) {
    const double restricted = wall && k >= ns && k < ns+dim ? 0. : value[k];
    forcing[i*nv+k] = restricted - coarse[i*nv+k];
  }
}

template <unsigned ns, unsigned dim>
__global__ void Inject(size_t n, const size_t* offsets, const unsigned* children, const double* coarse,
                       Connectivity fineMesh, bool startup, double* out) {
  constexpr unsigned nv = ns + dim + 2;
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (size_t p = offsets[i]; p < offsets[i+1]; ++p) {
    const size_t j = children[p];
    const bool wall = startup && ViscousWall(fineMesh, j);
    for (unsigned k = 0; k < nv; ++k)
      out[j*nv+k] = wall && k >= ns && k < ns+dim ? 0. : coarse[i*nv+k];
    if (startup) ProjectEulerWall<dim>(fineMesh, j, out+j*nv);
  }
}

template <unsigned nv>
__global__ void SmoothCorrection(size_t n, Connectivity mesh, const Edge* edges, const double* original,
                                  const double* input, double coeff, double* out) {
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (mesh.boundaryOffsets[i] != mesh.boundaryOffsets[i+1]) {
    for (unsigned k = 0; k < nv; ++k) out[i*nv+k] = original[i*nv+k];
    return;
  }
  double sum[nv]{};
  for (size_t p = mesh.offsets[i]; p < mesh.offsets[i+1]; ++p) {
    const int id = mesh.neighbors[p];
    const auto& edge = edges[abs(id)-1];
    const size_t j = id > 0 ? edge.right : edge.left;
    for (unsigned k = 0; k < nv; ++k) sum[k] += input[j*nv+k];
  }
  const double scale = 1./(1.+coeff*double(mesh.offsets[i+1]-mesh.offsets[i]));
  for (unsigned k = 0; k < nv; ++k) out[i*nv+k] = (original[i*nv+k]+coeff*sum[k])*scale;
}

__global__ void ApplyCorrection(size_t n, const double* change, double damping, double* state) {
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i < n && !isnan(change[i])) state[i] += damping*change[i];
}

__global__ void CorrectionNorm(size_t n, const double* change, double* result) {
  __shared__ double values[threads];
  double sum = 0.;
  for (size_t i = threadIdx.x; i < n; i += blockDim.x) sum += change[i]*change[i];
  const unsigned t = threadIdx.x;
  values[t] = sum;
  for (unsigned w = threads/2; w; w /= 2) {
    __syncthreads();
    if (t < w) values[t] += values[t+w];
  }
  if (!t) *result = values[0];
}
