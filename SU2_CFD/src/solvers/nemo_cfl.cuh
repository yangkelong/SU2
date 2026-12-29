/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// CSolver::AdaptCFLNumber applied to NEMO's nSpecies + nDim + 2 residuals.
// The residual history and local CFL/relaxation arrays never leave the
// device between iterations. MPI only combines scalar reductions.
struct CflHistory {
  double previous, delta[100], squares[maxVar];
  unsigned next;
  bool reset, reduce, increase;
};

__global__ void ResetCfl(size_t n, double initial, double* cfl, CflHistory* h) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) cfl[i] = initial;
  if (i == 0) *h = {};
}

__global__ void DecideCfl(Options options, int nv, unsigned long iter, CflHistory* h, const Stats* stats) {
  const auto* p = options.adapt;
  const double linear = stats->estimated, tol = fmax(p[4], options.tolerance);
  h->reset = linear > 0.99;
  h->reduce = linear > 1.2*tol && iter >= p[5];
  h->increase = linear < tol && iter >= p[5];
  const unsigned count = options.history;
  if (!count) return;
  double value = 0.;
  for (int k = 0; k < nv; ++k) value += log10(fmax(1.e-32, sqrt(h->squares[k]/options.global)));
  value /= nv;
  const double change = value - h->previous;
  h->previous = value;
  h->delta[h->next] = iter == 1 && change > 10. ? 0. : change;
  h->next = (h->next+1) % count;
  if (iter < count) return;
  unsigned changes = 0;
  double total = 0.;
  for (unsigned j = 0; j < count; ++j) {
    total += h->delta[j];
    if (j && ((h->delta[j-1] > 0) != (h->delta[j] > 0))) ++changes;
  }
  h->reduce |= changes > count/4 && total > -0.5;
  if (total > 2.) {
    h->reset = true;
    h->next = 0;
    for (unsigned j = 0; j < count; ++j) h->delta[j] = 0.;
  }
}

struct CflRange { double low, high, sum; };

__device__ inline void Merge(CflRange& a, const CflRange& b) {
  a.low = fmin(a.low,b.low);
  a.high = fmax(a.high,b.high);
  a.sum += b.sum;
}

template <bool final>
__global__ void AdaptCfl(size_t n, Options o, const CflHistory* h, const double* alpha,
                          double* cfl, CflRange* partial, Stats* result, double base = 0., double scale = 1.) {
  const unsigned t = threadIdx.x;
  CflRange range{DBL_MAX, 0., 0.};
  for (size_t i = size_t(blockIdx.x)*threads + t; i < n; i += size_t(gridDim.x)*threads) {
    if constexpr (final) {
      Merge(range,partial[i]);
    } else {
      const double relax = alpha ? alpha[i] : 1.;
      const double factor = (h->reduce || relax < 0.1) ? o.adapt[0] :
                             (h->increase && relax >= 1.) ? o.adapt[1] : 1.;
      const double candidate = (o.coarse ? base : cfl[i]) * factor;
      const double next = h->reset || candidate <= o.adapt[2] ? o.adapt[2] * scale :
                          candidate >= o.adapt[3] ? o.adapt[3] * scale : candidate;
      cfl[i] = next;
      if (!o.coarse) Merge(range,{next,next,next});
    }
  }
  if (o.coarse) return;
  __shared__ CflRange shared[threads];
  shared[t] = range;
  for (unsigned half = threads/2; half; half /= 2) {
    __syncthreads();
    if (t < half) Merge(shared[t],shared[t+half]);
  }
  if (t == 0) {
    if constexpr (final) {
      result->minCfl = shared[0].low;
      result->maxCfl = shared[0].high;
      result->sumCfl = shared[0].sum;
    } else {
      partial[blockIdx.x] = shared[0];
    }
  }
}

// CFVMFlowSolverBase reduces the uncapped local time step, then clips
// individual steps. Time stepping uses the global minimum on every point.
__global__ void ApplyTimeStep(size_t n, Options o, const Stats* stats, double* dt) {
  const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (o.unsteadyCfl && !o.dualOrder) dt[i] = stats->minDt;
  else {
    dt[i] = fmin(dt[i],o.maxDt);
    if (o.dualOrder && !o.steps) dt[i] = fmin(dt[i],(2./3.)*o.dt);
  }
}
