/*!
 * \file su2_lusgs_ras.cuh
 * \brief One-ring restricted additive Schwarz with partition-local multicolor LU-SGS.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/// Each subdomain numbers its core first, followed by the one-ring overlap.
struct LuSgsRasView {
  const unsigned *domainOffsets, *points, *order, *row, *split;
  const IluEntry* entry;
};

/// Color the induced local subgraphs independently. Each owned point belongs to exactly one core.
struct LuSgsRasPattern {
  static constexpr unsigned overlapLayers = 1;
  unsigned domains = 0, scratchPoints = 0;
  size_t repeatedPoints = 0;
  std::vector<unsigned> domainOffsets{0}, coreOffsets{0}, points, order, row{0}, split;
  std::vector<IluEntry> entry;
  std::vector<std::vector<unsigned>> colors;

  /// Count repeated entries and size scratch storage for the largest subdomain.
  LuSgsRasPattern(const Mesh& mesh, unsigned owned, unsigned requested) {
    if (!owned) return;
    domains = std::min(owned, std::max(1u, requested));
    colors.resize(domains);
    std::vector<unsigned> local(owned, std::numeric_limits<unsigned>::max());
    for (unsigned d = 0; d < domains; ++d) {
      const unsigned coreBegin = size_t(owned) * d / domains;
      const unsigned coreEnd = size_t(owned) * (d + 1) / domains;
      const unsigned base = points.size();
      coreOffsets.push_back(coreEnd);
      for (unsigned i = coreBegin; i < coreEnd; ++i) {
        local[i] = points.size() - base;
        points.push_back(i);
      }
      for (unsigned i = coreBegin; i < coreEnd; ++i) {
        for (unsigned a = mesh.row[i]; a < mesh.row[i + 1]; ++a) {
          const int idx = mesh.incident[a];
          const auto& edge = mesh.edges[std::abs(idx) - 1];
          const unsigned j = idx > 0 ? edge.right : edge.left;
          if (j < owned && local[j] == std::numeric_limits<unsigned>::max()) {
            local[j] = points.size() - base;
            points.push_back(j);
          }
        }
      }
      const unsigned count = points.size() - base;
      repeatedPoints += count - (coreEnd - coreBegin);
      scratchPoints = std::max(scratchPoints, count);
      std::vector<unsigned> color(count), used;
      for (unsigned i = 0; i < count; ++i) {
        const unsigned global = points[base + i];
        for (unsigned a = mesh.row[global]; a < mesh.row[global + 1]; ++a) {
          const int idx = mesh.incident[a];
          const auto& edge = mesh.edges[std::abs(idx) - 1];
          const unsigned j = idx > 0 ? edge.right : edge.left;
          if (j >= owned || local[j] == std::numeric_limits<unsigned>::max()) continue;
          entry.push_back({local[j], a});
          if (local[j] < i) {
            const unsigned c = color[local[j]];
            used[c] = i + 1;
          }
        }
        row.push_back(entry.size());
        unsigned c = 0;
        while (c < used.size() && used[c] == i + 1) ++c;
        if (c == used.size()) used.push_back(0);
        color[i] = c;
      }
      for (unsigned i = 0; i < count; ++i) {
        const unsigned first = row[base + i], last = row[base + i + 1];
        std::sort(entry.begin() + first, entry.begin() + last, [&](IluEntry a, IluEntry b) {
          if (color[a.column] != color[b.column]) return color[a.column] < color[b.column];
          return a.column < b.column;
        });
        unsigned a = first;
        while (a < last && color[entry[a].column] < color[i]) ++a;
        split.push_back(a);
      }
      auto& offsets = colors[d];
      offsets.assign(used.size() + 1, 0);
      for (const auto c : color) ++offsets[c + 1];
      for (unsigned c = 1; c < offsets.size(); ++c) offsets[c] += offsets[c - 1];
      auto next = offsets;
      order.resize(base + count);
      for (unsigned i = 0; i < count; ++i) order[base + next[color[i]]++] = i;
      domainOffsets.push_back(points.size());
      // Forget both core and halo indices before mapping the next subdomain.
      for (unsigned i = 0; i < count; ++i) local[points[base + i]] = std::numeric_limits<unsigned>::max();
    }
  }
};

/// Sweep one color in subdomain numbering and use partition indices to access matrix blocks and constraints.
template <int K, bool Forward, int D>
__global__ void solveLUSGS(View<D> v, LuSgsRasView f, unsigned domain, unsigned begin, unsigned end,
                           const double* x, double* work) {
  const size_t id = begin + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= end || v.krylov->done) return;
  const unsigned base = f.domainOffsets[domain];
  const unsigned local = f.order[id];
  const unsigned slot = base + local;
  const size_t i = f.points[slot];
  const size_t first = Forward ? f.row[slot] : f.split[slot];
  const size_t last = Forward ? f.split[slot] : f.row[slot + 1];

  double values[K]{}, transformed[K]{}, block[K * K];
  if constexpr (Forward)
    for (int k = 0; k < K; ++k) values[k] = x[i * K + k];
  for (size_t a = first; a < last; ++a) {
    iluBlock<K>(v, i, f.entry[a].incident, block);
    multiplyAdd<K>(block, work + size_t(f.entry[a].column) * K, Forward ? -1.0 : 1.0, values);
  }
  multiplyAdd<K>(v.inverse + i * K * K, values, 1.0, transformed);
  for (int k = 0; k < K; ++k)
    work[local * K + k] = Forward ? transformed[k] : work[local * K + k] - transformed[k];
}

/// Write only the disjoint core. Values in the overlap enter the local solve but are never added twice.
template <int K, int D>
__global__ void restrictLUSGS(View<D> v, LuSgsRasView f, unsigned domain, unsigned core,
                              const double* work, double* z) {
  const unsigned local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= core || v.krylov->done) return;
  const size_t i = f.points[f.domainOffsets[domain] + local];
  for (int k = 0; k < K; ++k) z[i * K + k] = work[local * K + k];
}
