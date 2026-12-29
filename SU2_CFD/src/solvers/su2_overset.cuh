/*!
 * \file su2_overset.cuh
 * \brief Snapshot interpolation for point-based static overset grids.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/* Sources before o.points refer to local owned unknowns. The rest index
 * the packed donor exchange, not mesh halo slots. Reordering entire rows
 * allows local work to overlap communication without changing summation order. */
struct OversetView {
  unsigned local = 0, count = 0;
  const unsigned *rows = nullptr, *receiver = nullptr, *offset = nullptr, *source = nullptr;
  const double* weight = nullptr;
  double* pending = nullptr;
};

template <int K, int D>
__global__ void interpolateOverset(Options o, View<D> v, OversetView plan, unsigned first, unsigned end) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x + first;
  if (row >= end) return;
  const auto r = plan.rows[row];
  const auto* field = K == D + 2 ? v.solution : v.scalar;
  double sum[K]{};
  for (unsigned t = plan.offset[r]; t < plan.offset[r + 1]; ++t) {
    const size_t src = plan.source[t];
    const auto* donor = src < o.points ? field + src * K : v.remoteDonors + (src - o.points) * K;
    const auto w = plan.weight[t];
    for (int k = 0; k < K; ++k) sum[k] += w * donor[k];
  }
  for (int k = 0; k < K; ++k) plan.pending[size_t(r) * K + k] = sum[k];
}

/* LAGGED admits signed weights and chains of receivers. Writing while
 * gathering would make both local chains and MPI cut chains order dependent. */
template <int K, int D>
__global__ void commitOverset(Options o, View<D> v, OversetView plan, bool probe) {
  const size_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= plan.count) return;
  const size_t i = plan.receiver[r];
  const auto* values = plan.pending + r * K;
  if constexpr (K == D + 2) {
    auto* u = v.solution + i * K;
    for (int k = 0; k < K; ++k) u[k] = values[k];
    if (!probe) primitive(u, o, v.state[i], v.report, o.sst ? v.scalar[i * 2] : 0.0);
  } else if constexpr (K == 1) {
    const auto rho = v.state[i].rho;
    const auto nu = values[0];
    v.scalar[i] = nu;
    v.eddy[i] = rho * nu * fv1(nu * rho / laminarViscosity(o, v.state[i]));
  } else {
    static_assert(K == 2);
    if (v.overset[i] == 3) return;  // SST wall condition belongs to the receiving mesh.
    if (!isfinite(values[0]) || !isfinite(values[1])) atomicExch(&v.report->failed, 1);
    v.scalar[2*i]   = fmin(1.e10, fmax(1.e-10, values[0]));
    v.scalar[2*i+1] = fmin(1.e15, fmax(1.e-4, values[1]));
  }
}
