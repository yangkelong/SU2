/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Right-preconditioned BiCGSTAB as in CSysSolve. The original right-hand side
// is the shadow residual because each implicit correction starts at zero.
struct BiCGData {
  double alpha, beta, omega, rho, nextRho, denominator, numerator, best;
  bool save;
};

__global__ void StartBiCG(KrylovData* data, BiCGData* b) {
  b->alpha = b->omega = b->rho = 1;
  b->best = data->norm0;
  b->save = false;
}

enum class BiCGOperation { Beta, Alpha, Omega, Check };

__global__ void BiCGScalar(KrylovData* data, BiCGData* b, BiCGOperation op, unsigned i, double tol) {
  if (data->done) return;
  b->save = false;
  switch (op) {
    case BiCGOperation::Beta:
      if (!b->rho || !b->omega || !b->nextRho) {
        data->done = true;
        return;
      }
      b->beta = (b->nextRho / b->rho) * (b->alpha / b->omega);
      b->rho = b->nextRho;
      data->failed = !isfinite(b->beta);
      break;
    case BiCGOperation::Alpha:
      b->alpha = b->rho / b->denominator;
      data->failed = !isfinite(b->alpha);
      break;
    case BiCGOperation::Omega:
      // An exact alpha step leaves a zero stabilization vector.
      b->omega = b->denominator ? b->numerator / b->denominator : 0.;
      data->failed = !isfinite(b->omega);
      break;
    case BiCGOperation::Check: {
      const double norm = sqrt(data->squared);
      data->failed = !isfinite(norm);
      if (norm < b->best) {
        b->save = true;
        b->best = norm;
        data->relative = norm / data->norm0;
      }
      data->done = norm < tol * data->norm0 || b->omega == 0.;
      // CSysSolve reports the zero-based index for an early convergence break.
      data->iterations = data->done ? i : i + 1;
      break;
    }
  }
  if (data->failed) data->done = true;
}

__global__ void DirectionBiCG(size_t size, const KrylovData* data, const BiCGData* b, const double* r,
                              const double* v, double* p) {
  if (data->done) return;
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < size) p[j] = b->beta * (p[j] - b->omega * v[j]) + r[j];
}

__global__ void AddBiCG(size_t size, const KrylovData* data, const double* coeff, const double* z,
                        const double* az, double* x, double* r) {
  if (data->done) return;
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < size) {
    x[j] += *coeff * z[j];
    r[j] -= *coeff * az[j];
  }
}

__global__ void SaveBiCG(size_t size, const BiCGData* b, const double* x, double* best) {
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < size && b->save) best[j] = x[j];
}

// All decisions stay on the device. Keep exactly six work vectors, independent
// of the iteration budget. The final check explicitly forms b - A*x_best.
template <class Precondition, class Product>
void SolveBiCG(Halo& halo, KrylovSystem s, BiCGData* b, unsigned steps, double tol, Precondition prec, Product product) {
  const size_t bytes = s.size * sizeof(double);
  auto* data = s.data;
  auto* r = s.basis;
  auto* p = r + s.size;
  auto* v = p + s.size;
  auto* t = v + s.size;
  auto* z = s.directions;
  auto* best = z + s.size;
  auto dot = [&](const double* a, const double* c, double* out) {
    if (!s.partials) Check(cudaMemsetAsync(out, 0, sizeof(double), s.stream), "clear BiCGSTAB dot");
    fgmres::dots(s, 1, a, c, out);
    halo.Sum(out, 1);
  };
  Check(cudaMemsetAsync(data, 0, sizeof(KrylovData), s.stream), "reset BiCGSTAB");
  Check(cudaMemsetAsync(s.increment, 0, bytes, s.stream), "clear BiCGSTAB increment");
  Check(cudaMemsetAsync(best, 0, bytes, s.stream), "clear BiCGSTAB best");
  Check(cudaMemsetAsync(p, 0, 2 * bytes, s.stream), "clear BiCGSTAB search");
  Check(cudaMemcpyAsync(r, s.rhs, bytes, cudaMemcpyDeviceToDevice, s.stream), "initial BiCGSTAB residual");
  dot(r, r, &data->squared);
  fgmres::initialize<<<1, 1, 0, s.stream>>>(tol, true, data);
  StartBiCG<<<1, 1, 0, s.stream>>>(data, b);
  constexpr unsigned block = fgmres::threads;
  for (unsigned i = 0; i < steps; ++i) {
    auto scalar = [&](BiCGOperation op) { BiCGScalar<<<1, 1, 0, s.stream>>>(data, b, op, i, tol); };
    dot(r, s.rhs, &b->nextRho);
    scalar(BiCGOperation::Beta);
    DirectionBiCG<<<s.grid, block, 0, s.stream>>>(s.size, data, b, r, v, p);
    prec(p, z);
    product(z, v);
    dot(s.rhs, v, &b->denominator);
    scalar(BiCGOperation::Alpha);
    AddBiCG<<<s.grid, block, 0, s.stream>>>(s.size, data, &b->alpha, z, v, s.increment, r);
    prec(r, z);
    product(z, t);
    dot(t, t, &b->denominator);
    dot(t, r, &b->numerator);
    scalar(BiCGOperation::Omega);
    AddBiCG<<<s.grid, block, 0, s.stream>>>(s.size, data, &b->omega, z, t, s.increment, r);
    dot(r, r, &data->squared);
    scalar(BiCGOperation::Check);
    SaveBiCG<<<s.grid, block, 0, s.stream>>>(s.size, b, s.increment, best);
  }
  Check(cudaMemcpyAsync(s.increment, best, bytes, cudaMemcpyDeviceToDevice, s.stream), "select BiCGSTAB solution");
  fgmres::beginCheck<<<1, 1, 0, s.stream>>>(data);
  product(s.increment, t);
  fgmres::residual<<<s.grid, block, 0, s.stream>>>(s.size, s.rhs, t, r, data);
  dot(r, r, &data->squared);
  fgmres::finishCheck<<<1, 1, 0, s.stream>>>(data);
}
