/*!
 * \file su2_adaptive_cfl.cuh
 * \brief Local CFL control shared by all partitions, following CSolver::AdaptCFLNumber.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

struct CflDecision {
  unsigned long iteration;
  bool reset, reduce, increase;
};
struct CflHistory {
  CflDecision decision;
  unsigned next;
  double previous, delta[100];
};

__global__ void resetCfl(Options o, double* cfl) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < o.points) cfl[i] = o.cfl;
}

/*--- Evaluate convergence on the global residuals once. The other devices
 * only need the decision, never a copy of another partition's CFL field. ---*/
template <int D>
__global__ void decideCfl(Options o, const Report* flow, const ScalarReport* extra, CflHistory* history) {
  auto& d = history->decision;
  const auto it = d.iteration++;
  const double linear = o.steps ? fmax(flow->cflLinearResidual, extra ? extra->cflLinearResidual : 0.0) : o.epsilon;
  const double target = fmax(o.adapt[4], o.tolerance);
  d.reset = linear > 0.99;
  d.reduce = it >= o.adapt[5] && linear > 1.2 * target;
  d.increase = it >= o.adapt[5] && linear < target;
  if (!o.historyLength) return;

  double value = 0;
  for (int k = 0; k < D + 2; ++k) value += log10(flow->rms[k]);
  for (unsigned k = 0; k < o.scalars; ++k) value += log10(extra->rms[k]);
  value /= D + 2 + o.scalars;
  const double change = value - history->previous;
  history->previous = value;
  history->delta[history->next] = it == 1 && change > 10 ? 0 : change;
  history->next = (history->next + 1) % o.historyLength;
  if (it < o.historyLength) return;
  unsigned flips = 0;
  double total = 0;
  for (unsigned j = 0; j < o.historyLength; ++j) {
    total += history->delta[j];
    if (j && (history->delta[j - 1] > 0) != (history->delta[j] > 0)) ++flips;
  }
  d.reduce |= flips > o.historyLength / 4 && total > -0.5;
  if (total > 2) {
    d.reset = true;
    history->next = 0;
    for (unsigned j = 0; j < o.historyLength; ++j) history->delta[j] = 0;
  }
}

__device__ inline void mergeCfl(CflStats& out, CflStats x) {
  out.minimum = fmin(out.minimum, x.minimum);
  out.maximum = fmax(out.maximum, x.maximum);
  out.sum += x.sum;
}

template <bool Final>
__global__ void adaptCfl(Options o, const CflHistory* history, const double* relax, double* cfl,
                         unsigned count, CflStats* partial, Report* report) {
  __shared__ CflStats shared[threads];
  const unsigned t = threadIdx.x;
  CflStats stats{DBL_MAX, 0, 0};
  for (size_t i = size_t(blockIdx.x) * threads + t; i < count; i += size_t(gridDim.x) * threads) {
    if constexpr (Final) {
      mergeCfl(stats, partial[i]);
    } else {
      const auto d = history->decision;
      double factor = 1;
      if (d.reduce || relax[i] < 0.1) factor = o.adapt[0];
      else if (d.increase && relax[i] >= 1) factor = o.adapt[1];
      const double next = d.reset ? o.adapt[2] : fmax(o.adapt[2], fmin(o.adapt[3], cfl[i] * factor));
      cfl[i] = next;
      mergeCfl(stats, {next, next, next});
    }
  }
  shared[t] = stats;
  for (unsigned stride = threads / 2; stride; stride /= 2) {
    __syncthreads();
    if (t < stride) mergeCfl(shared[t], shared[t + stride]);
  }
  if (t == 0) {
    if constexpr (Final) report->cfl = shared[0];
    else partial[blockIdx.x] = shared[0];
  }
}

__global__ void combineCfl(unsigned count, const Report* parts, Report* report) {
  for (unsigned p = 1; p < count; ++p) mergeCfl(report->cfl, parts[p].cfl);
}
