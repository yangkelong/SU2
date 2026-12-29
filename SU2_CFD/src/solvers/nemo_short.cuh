/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Short recurrences share the reduction workspace, halo products and
// independent b - Ax check with the other resident linear solvers.
struct ShortData {
  double rz, previous, denominator, alpha, beta;
};

__global__ void ShortDirection(size_t n, const KrylovData* data, const ShortData* c,
                               const double* z, double* p, bool first) {
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n && !data->done) p[j] = first ? z[j] : z[j] + c->beta * p[j];
}

__global__ void ShortScalar(KrylovData* data, ShortData* c, bool direction, unsigned i, double omega, bool cg) {
  if (data->done) return;
  if (direction) {
    c->beta = i ? c->rz / c->previous : 0.;
    c->previous = c->rz;
    data->failed = !isfinite(c->beta);
  } else {
    c->alpha = omega;
    if (cg) c->alpha = c->rz / c->denominator;
    data->failed = !isfinite(c->alpha);
  }
  if (data->failed) data->done = true;
}

__global__ void ShortCheck(KrylovData* data, unsigned i, double tol) {
  if (data->done) return;
  const double norm = sqrt(data->squared);
  data->failed = !isfinite(norm);
  data->relative = norm / data->norm0;
  data->done = data->failed || norm < tol * data->norm0;
  data->iterations = data->done ? i : i + 1;
}

__global__ void LastRelaxation(size_t n, const KrylovData* data, double omega, const double* p, double* x) {
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < n && !data->done) x[j] += omega * p[j];
}

__global__ void InnerRhs(size_t size, const KrylovData* outer, const double* input, double* rhs) {
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < size) rhs[j] = outer->done ? 0. : input[j];
}

__global__ void InnerStatus(const KrylovData* inner, KrylovData* outer) {
  if (!outer->done && inner->failed) {
    outer->failed = 1;
    outer->done = true;
  }
}

template <class Precondition, class Product>
void SolveShort(Halo& halo, KrylovSystem s, ShortData* c, unsigned steps, double tol, double omega, bool cg,
                Precondition prec, Product product, bool inner = false) {
  const size_t bytes = s.size * sizeof(double);
  constexpr unsigned block = fgmres::threads;
  auto* data = s.data;
  auto* r = s.basis;
  auto* ax = r + s.size;
  auto* z = s.directions;
  auto* p = cg ? z + s.size : z;
  auto dot = [&](const double* a, const double* b, double* out) {
    if (!s.partials) Check(cudaMemsetAsync(out, 0, sizeof(double), s.stream), "clear linear dot product");
    fgmres::dots(s, 1, a, b, out);
    halo.Sum(out, 1);
  };
  Check(cudaMemsetAsync(data, 0, sizeof(KrylovData), s.stream), "reset short recurrence");
  Check(cudaMemsetAsync(s.increment, 0, bytes, s.stream), "clear short recurrence increment");
  Check(cudaMemcpyAsync(r, s.rhs, bytes, cudaMemcpyDeviceToDevice, s.stream), "initial residual");
  const bool fixed = !cg && tol < DBL_EPSILON;
  if (!inner) {
    dot(r, r, &data->squared);
    fgmres::initialize<<<1, 1, 0, s.stream>>>(tol, true, data);
  }
  for (unsigned i = 0; i < steps; ++i) {
    prec(r, z);
    if (cg) {
      dot(r, z, &c->rz);
      ShortScalar<<<1, 1, 0, s.stream>>>(data, c, true, i, 0., true);
      ShortDirection<<<s.grid, block, 0, s.stream>>>(s.size, data, c, z, p, !i);
    }
    if (fixed && i + 1 == steps) {
      // CSysSolve's fixed smoother does not need the last product.
      LastRelaxation<<<s.grid, block, 0, s.stream>>>(s.size, data, omega, p, s.increment);
    } else {
      product(p, ax);
      if (cg) dot(ax, p, &c->denominator);
      ShortScalar<<<1, 1, 0, s.stream>>>(data, c, false, i, omega, cg);
      AddBiCG<<<s.grid, block, 0, s.stream>>>(s.size, data, &c->alpha, p, ax, s.increment, r);
    }
    if (!fixed || (!inner && i + 1 == steps)) {
      dot(r, r, &data->squared);
      ShortCheck<<<1, 1, 0, s.stream>>>(data, i, tol);
    }
  }
  if (inner) return;
  fgmres::beginCheck<<<1, 1, 0, s.stream>>>(data);
  product(s.increment, ax);
  fgmres::residual<<<s.grid, block, 0, s.stream>>>(s.size, s.rhs, ax, r, data);
  dot(r, r, &data->squared);
  fgmres::finishCheck<<<1, 1, 0, s.stream>>>(data);
}
