/*!
 * \file su2_lusgs.cuh
 * \brief Partition-local multicolor and level-scheduled block LU-SGS.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/// Local color permutation with each row split into earlier and later colors.
struct LuSgsColorView {
  const unsigned *order, *row, *split;
  const IluEntry* entry;
};

/// Device row permutations for natural ordering. The first points rows are owned.
struct LuSgsLevelView {
  const unsigned *forward, *backward;
  unsigned points;
};

/// Independent schedules for the lower and upper triangles in original local row order.
struct LuSgsLevelPattern {
  std::vector<unsigned> forward, backward, forwardOffsets, backwardOffsets;

  /// Build dependencies among owned rows only. Off-partition entries remain in the Krylov operator.
  LuSgsLevelPattern(const Mesh& mesh, unsigned points) : forward(points), backward(points) {
    std::vector<unsigned> forwardLevel(points), backwardLevel(points);
    for (unsigned i = 0; i < points; ++i) {
      for (unsigned a = mesh.row[i]; a < mesh.row[i + 1]; ++a) {
        const int idx = mesh.incident[a];
        const auto& edge = mesh.edges[std::abs(idx) - 1];
        const unsigned j = idx > 0 ? edge.right : edge.left;
        if (j < i) forwardLevel[i] = std::max(forwardLevel[i], forwardLevel[j] + 1);
      }
    }
    for (unsigned ii = points; ii-- > 0;) {
      const unsigned i = ii;
      for (unsigned a = mesh.row[i]; a < mesh.row[i + 1]; ++a) {
        const int idx = mesh.incident[a];
        const auto& edge = mesh.edges[std::abs(idx) - 1];
        const unsigned j = idx > 0 ? edge.right : edge.left;
        if (j > i && j < points) backwardLevel[i] = std::max(backwardLevel[i], backwardLevel[j] + 1);
      }
    }
    schedule(forwardLevel, forward, forwardOffsets);
    schedule(backwardLevel, backward, backwardOffsets);
  }

 private:
  /// Group rows by level into contiguous ranges with an exclusive end offset.
  static void schedule(const std::vector<unsigned>& level, std::vector<unsigned>& order,
                       std::vector<unsigned>& offsets) {
    unsigned levels = 0;
    for (const auto value : level) levels = std::max(levels, value + 1);
    offsets.assign(levels + 1, 0);
    for (const auto value : level) ++offsets[value + 1];
    for (unsigned k = 0; k < levels; ++k) offsets[k + 1] += offsets[k];
    auto next = offsets;
    for (unsigned i = 0; i < level.size(); ++i) order[next[level[i]]++] = i;
  }
};

/*!
 * \brief Apply one independent color or dependency level of the partition-local block LU-SGS solve.
 * \param[in] v Local matrix, diagonal inverse and Krylov state.
 * \param[in] f Color-split rows or the original ordering grouped by dependency level.
 * \param[in] begin First scheduled row index.
 * \param[in] end Exclusive end of the scheduled range.
 * \param[in] x Right-hand side for the forward sweep.
 * \param[in,out] z Stores y from (D+L)y=x, then overwrites it in place with the solution of (D+U)z=Dy.
 */
template <int K, bool Forward, int D, class Schedule>
__global__ void solveLUSGS(View<D> v, Schedule f, unsigned begin, unsigned end, const double* x, double* z) {
  const size_t id = begin + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= end || v.krylov->done) return;

  constexpr bool colored = std::is_same_v<Schedule, LuSgsColorView>;
  size_t i, first, last;
  if constexpr (colored) {
    i = f.order[id];
    first = Forward ? f.row[i] : f.split[i];
    last = Forward ? f.split[i] : f.row[i + 1];
  } else {
    i = (Forward ? f.forward : f.backward)[id];
    first = v.row[i];
    last = v.row[i + 1];
  }

  double work[K]{}, transformed[K]{}, block[K * K];
  if constexpr (Forward)
    for (int k = 0; k < K; ++k) work[k] = x[i * K + k];
  for (size_t a = first; a < last; ++a) {
    unsigned j;
    size_t incident = a;
    if constexpr (colored) {
      j = f.entry[a].column;
      incident = f.entry[a].incident;
    } else {
      const int idx = v.incident[a];
      const auto& edge = v.edges[abs(idx) - 1];
      j = idx > 0 ? edge.right : edge.left;
      if (j >= f.points || (Forward ? j >= i : j <= i)) continue;
    }
    iluBlock<K>(v, i, incident, block);
    multiplyAdd<K>(block, z + size_t(j) * K, Forward ? -1.0 : 1.0, work);
  }
  multiplyAdd<K>(v.inverse + i * K * K, work, 1.0, transformed);
  for (int k = 0; k < K; ++k) z[i * K + k] = Forward ? transformed[k] : z[i * K + k] - transformed[k];
}
