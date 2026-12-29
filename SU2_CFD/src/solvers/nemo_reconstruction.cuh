/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Static NEMO mesh. Neighbors follow the native gradient
// ordering. Incidence instead follows Upwind_Residual's edge loop.
template <unsigned ns, unsigned dim>
__device__ double Projection(const double* v, const double* normal) {
  double vn = 0;
  for (unsigned k = 0; k < dim; ++k) vn += v[ns + 2 + k] * normal[k];
  return vn;
}

template <unsigned ns, unsigned dim>
__global__ void LocalTime(size_t n, const Edge* edges, Connectivity mesh, const double* volume,
                          const double* prim, Options opts, const double* localCfl, double* dt, double* spectral = nullptr) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  constexpr unsigned np = ns + 8 + dim, sound = ns + 5 + dim;
  const double* v = prim + np * i;
  double radius = 0., visc = 0.;
  for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
    const int id = mesh.neighbors[p];
    const auto& edge = edges[abs(id) - 1];
    const size_t j = id > 0 ? edge.right : edge.left;
    const auto* w = prim + np * j;
    const double vn = 0.5 * (Projection<ns, dim>(v, edge.normal) + Projection<ns, dim>(w, edge.normal));
    const double area = Area<dim>(edge.normal);
    radius += fabs(vn) + 0.5 * (v[sound] + w[sound]) * area;
    if (opts.viscous) {
      const auto &a = mesh.z[i], &b = mesh.z[j];
      const double rho = 0.5 * (v[sound - 2] + w[sound - 2]);
      const double cv = 0.5 * (v[sound + 1] + v[sound + 2] + w[sound + 1] + w[sound + 2]) / rho;
      const double k = 0.5 * (a.ktr + b.ktr + a.kve + b.kve);
      visc += (4. / 3. * (0.5 * (a.mu + b.mu)) + k / cv) / rho * (area * area);
    }
  }
  for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
    const auto& b = mesh.boundaries[p];
    if (b.exterior == Boundary::wall) continue;
    const double area = Area<dim>(b.normal);
    radius += fabs(Projection<ns, dim>(v, b.normal)) + v[sound] * area;
    if (opts.viscous) {
      const auto& z = mesh.z[i];
      const double rho = v[sound - 2], cv = (v[sound + 1] + v[sound + 2]) / rho;
      visc += (4. / 3. * z.mu + (z.ktr + z.kve) / cv) / rho * (area * area);
    }
  }
  if (spectral) spectral[i] = radius;
  if (!dt) return;
  const double cfl = localCfl ? localCfl[i] : opts.cfl;
  dt[i] = cfl * volume[i] / radius;
  if (opts.viscous && visc > 0.) dt[i] = fmin(dt[i], cfl * 0.25 * volume[i] * volume[i] / visc);
}

__global__ void TimeRange(size_t n, const double* dt, Stats* stats, const double* cfl) {
  __shared__ double lo[threads], hi[threads], maxCfl[threads];
  const unsigned t = threadIdx.x;
  double a = DBL_MAX, b = 0, c = 0;
  for (size_t i = t; i < n; i += threads) {
    a = fmin(a, dt[i]);
    b = fmax(b, dt[i]);
    if (cfl) c = fmax(c, cfl[i]);
  }
  lo[t] = a;
  hi[t] = b;
  if (cfl) maxCfl[t] = c;
  for (unsigned w = threads / 2; w; w /= 2) {
    __syncthreads();
    if (t < w) {
      lo[t] = fmin(lo[t], lo[t + w]);
      hi[t] = fmax(hi[t], hi[t + w]);
      if (cfl) maxCfl[t] = fmax(maxCfl[t], maxCfl[t + w]);
    }
  }
  if (!t) {
    stats->minDt = lo[0];
    stats->maxDt = hi[0];
    if (cfl) stats->maxCfl = maxCfl[0];
  }
}

// Inverse normal matrix in the same triangular factorization as SU2.
template <unsigned count, unsigned dim>
__device__ void SolveGradient(const double (&m)[dim][dim], double* g) {
  constexpr double eps = DBL_EPSILON * DBL_EPSILON;
  const double a = sqrt(fmax(m[0][0], eps)), b = m[0][1] / a;
  const double d = sqrt(fmax(m[1][1] - b * b, eps));
  double c = 0, e = 0, f = 1;
  if constexpr (dim == 3) {
    c = m[0][2] / a;
    e = m[1][2] / d - m[0][2] * b / (a * d);
    f = sqrt(fmax(m[2][2] - e * e - c * c, eps));
  }
  const double det = a * d * f, det2 = det * det;
  double s[3][3]{};
  if (det2 > eps) {
    const double z11 = d * f, z12 = -b * f, z13 = b * e - c * d;
    const double z22 = a * f, z23 = -a * e, z33 = a * d;
    s[0][0] = (z11 * z11 + z12 * z12 + z13 * z13) / det2;
    s[0][1] = s[1][0] = (z12 * z22 + z13 * z23) / det2;
    s[0][2] = s[2][0] = z13 * z33 / det2;
    s[1][1] = (z22 * z22 + z23 * z23) / det2;
    s[1][2] = s[2][1] = z23 * z33 / det2;
    s[2][2] = z33 * z33 / det2;
  }
  for (unsigned k = 0; k < count; ++k) {
    double r[dim]{};
    for (unsigned i = 0; i < dim; ++i)
      for (unsigned j = 0; j < dim; ++j) r[i] += s[i][j] * g[k * dim + j];
    for (unsigned i = 0; i < dim; ++i) g[k * dim + i] = r[i];
  }
}

template <unsigned ns, unsigned dim>
__device__ void SymmetryGradient(const double* n, double* g) {
  double normal[dim]{}, velocity[dim]{}, nn = 0;
  for (unsigned i = 0; i < dim; ++i)
    for (unsigned j = 0; j < dim; ++j) {
      normal[i] += g[(ns + 2 + i) * dim + j] * n[j];
      velocity[j] += n[i] * g[(ns + 2 + i) * dim + j];
    }
  for (unsigned i = 0; i < dim; ++i) nn += n[i] * velocity[i];
  for (unsigned i = 0; i < dim; ++i)
    for (unsigned j = 0; j < dim; ++j) {
      auto& x = g[(ns + 2 + i) * dim + j];
      x -= normal[i] * n[j] + n[i] * velocity[j];
      x += 2 * n[i] * nn * n[j];
    }
  for (unsigned k = 0; k < ns + 8 + dim; ++k) {
    if (k >= ns + 2 && k < ns + 2 + dim) continue;
    double dot = 0;
    for (unsigned d = 0; d < dim; ++d) dot += n[d] * g[k * dim + d];
    for (unsigned d = 0; d < dim; ++d) g[k * dim + d] -= dot * n[d];
  }
}

template <unsigned ns, unsigned dim, bool auxiliary>
__device__ inline void CorrectBoundaryGradient(Connectivity mesh, size_t i, double* g) {
  constexpr unsigned np = auxiliary ? 3 : ns + 8 + dim;
  for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
    const auto& b = mesh.boundaries[p];
    if (b.exterior != Boundary::wall) continue;
    if constexpr (auxiliary) {
      for (unsigned k = 0; k < np; ++k) {
        double dot = 0.;
        for (unsigned d = 0; d < dim; ++d) dot += g[k * dim + d] * b.correction[d];
        for (unsigned d = 0; d < dim; ++d) g[k * dim + d] -= dot * b.correction[d];
      }
    } else {
      SymmetryGradient<ns, dim>(b.correction, g);
    }
  }
}

template <unsigned ns, unsigned dim, bool auxiliary = false>
__global__ void Gradients(size_t count, const Edge* edges, Connectivity mesh, const double* x,
                          const double* volume, const double* prim, Gradient mode, double* gradients, bool massFractions = false) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  constexpr unsigned np = auxiliary ? 3 : ns + 8 + dim;
  double g[np * dim]{}, m[dim][dim]{};
  const auto* v = prim + np * i;
  auto value = [=](const double* a, unsigned k) {
    return !auxiliary && massFractions && k < ns ? a[k] / a[ns + dim + 3] : a[k];
  };
  for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
    const int id = mesh.neighbors[p];
    const auto& edge = edges[abs(id) - 1];
    const size_t j = id > 0 ? edge.right : edge.left;
    const auto* w = prim + np * j;
    if (mode == Gradient::GreenGauss) {
      const double weight = (id > 0 ? 0.5 : -0.5) / volume[i];
      for (unsigned k = 0; k < np; ++k) {
        const double flux = weight * (value(v, k) + value(w, k));
        for (unsigned d = 0; d < dim; ++d) g[k * dim + d] += flux * edge.normal[d];
      }
    } else {
      double dx[dim], norm = 0;
      for (unsigned d = 0; d < dim; ++d) {
        dx[d] = x[j * dim + d] - x[i * dim + d];
        norm += dx[d] * dx[d];
      }
      if (mode == Gradient::Weighted && !(norm > 0)) continue;
      const double weight = mode == Gradient::Weighted ? 1 / norm : 1;
      for (unsigned d = 0; d < dim; ++d)
        for (unsigned l = d; l < dim; ++l) m[d][l] += dx[d] * dx[l] * weight;
      for (unsigned k = 0; k < np; ++k) {
        const double delta = weight * (w[k] - v[k]);
        for (unsigned d = 0; d < dim; ++d) g[k * dim + d] += dx[d] * delta;
      }
    }
  }
  if (mode == Gradient::GreenGauss) {
    for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p)
      for (unsigned k = 0; k < np; ++k)
        for (unsigned d = 0; d < dim; ++d)
          g[k * dim + d] += value(v, k) / volume[i] * mesh.boundaries[p].normal[d];
  } else {
    SolveGradient<np, dim>(m, g);
  }
  CorrectBoundaryGradient<ns,dim,auxiliary>(mesh, i, g);
  for (unsigned k = 0; k < np * dim; ++k) gradients[i * np * dim + k] = g[k];
}

#include "nemo_limiter.cuh"

// Per-variable ranges for the Wang limiter. Store (-min,max) so both
// halves use one collective, including when a rank owns very few nodes.
template <unsigned np, bool final>
__global__ void PrimitiveRange(size_t n, const double* input, double* result) {
  const unsigned k = blockIdx.y, t = threadIdx.x;
  double lo = -DBL_MAX, hi = -DBL_MAX;
  for (size_t i = size_t(blockIdx.x) * threads + t; i < n; i += gridDim.x * threads) {
    const double a = final ? input[2 * (k*n+i)] : -input[i*np+k];
    const double b = final ? input[2 * (k*n+i)+1] : input[i*np+k];
    lo = fmax(lo,a);
    hi = fmax(hi,b);
  }
  __shared__ double lower[threads], upper[threads];
  lower[t] = lo;
  upper[t] = hi;
  for (unsigned stride = threads/2; stride; stride /= 2) {
    __syncthreads();
    if (t < stride) {
      lower[t] = fmax(lower[t],lower[t+stride]);
      upper[t] = fmax(upper[t],upper[t+stride]);
    }
  }
  if (t == 0) {
    const unsigned offset = 2*(k*gridDim.x + blockIdx.x);
    result[offset] = lower[0];
    result[offset+1] = upper[0];
  }
}

// SU2 resets a point on any invalid extrapolation and releases it on
// the 21st good edge visit. Each thread owns the complete ordered history
// of one point. The two endpoints write distinct bytes, without atomics.
template <unsigned ns, unsigned dim, bool positive>
__global__ void FlagSides(size_t n, const Edge* edges, Connectivity mesh, Reconstruction<ns, dim, positive> rec,
                          unsigned char* remaining, Stats* stats) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned hold = remaining[i], fallback = 0, active = 0, limited = 0, invalid = 0;
  for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
    const int id = mesh.incidence[p];
    const size_t e = abs(id) - 1;
    const auto& edge = edges[e];
    const size_t j = id > 0 ? edge.right : edge.left;
    double v[ns + 8 + dim];
    auto state = su2nemo::SpeciesFace::Unchanged;
    const bool changed = rec.Extrapolate(i, j, rec.Factor(i, j), v, &state);
    limited += state == su2nemo::SpeciesFace::Limited;
    invalid += state == su2nemo::SpeciesFace::Invalid;
    bool bad = state == su2nemo::SpeciesFace::Invalid ||
               v[ns] < 50 || v[ns] > 80000 || v[ns + 1] < 50 || v[ns + 1] > 80000 ||
               v[ns + 2 + dim] < 0 || v[ns + 5 + dim] < 0;
    for (unsigned s = 0; s < ns; ++s) bad |= v[s] < 0;
    if (bad) hold = 21;
    else if (hold) --hold;
    rec.fallback[2 * e + (id < 0)] = hold != 0;
    fallback += hold != 0;
    active += !hold && changed;
  }
  remaining[i] = hold;
  if (limited) atomicAdd(&stats->limited, static_cast<unsigned long long>(limited));
  if (invalid) atomicAdd(&stats->invalidSpecies, static_cast<unsigned long long>(invalid));
  if (fallback) atomicAdd(&stats->fallback, static_cast<unsigned long long>(fallback));
  if (active) atomicAdd(&stats->reconstructed, static_cast<unsigned long long>(active));
}
