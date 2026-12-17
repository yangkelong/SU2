/*!
 * \file su2_lusgs_line.cuh
 * \brief Geometry-guided partition-local line block LU-SGS.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/// Device view of a disjoint path cover and its two line-dependency schedules.
struct LuSgsLineView {
  const unsigned *offsets, *rows, *rowLine, *forward, *backward;
  unsigned points;
};

/*!
 * Build a bounded path forest in decreasing order of geometric coupling. Edge weight is the squared dual-face
 * area divided by squared point distance, so short distances across large faces
 * attract lines in anisotropic meshes. Off-partition edges stay in the Krylov operator.
 */
template <int D>
struct LuSgsLinePattern {
  std::vector<unsigned> offsets, rows, rowLine, forward, backward, forwardOffsets, backwardOffsets;
  unsigned singletonLines = 0, minLength = 0, maxLength = 0;

  // Bound serial work per thread even on long structured chains.
  static constexpr unsigned maxLineLength = 32;

  /// Select disjoint paths and multicolor their quotient graph.
  LuSgsLinePattern(const Mesh& mesh, unsigned points) : offsets(1, 0), rowLine(points, invalid()) {
    struct Candidate {
      double strength;
      unsigned edge;
    };
    std::vector<double> strongest(points, 0.0);
    std::vector<Candidate> candidates;
    candidates.reserve(mesh.edges.size());
    for (unsigned e = 0; e < mesh.edges.size(); ++e) {
      const auto& edge = mesh.edges[e];
      if (edge.left >= points || edge.right >= points) continue;
      double area2 = 0, distance2 = 0;
      for (int d = 0; d < D; ++d) {
        area2 += edge.normal[d] * edge.normal[d];
        const double delta = mesh.coord[size_t(edge.right) * D + d] - mesh.coord[size_t(edge.left) * D + d];
        distance2 += delta * delta;
      }
      const double strength = area2 / std::max(distance2, 1.e-30);
      if (!(strength > 0.0) || !std::isfinite(strength)) continue;
      strongest[edge.left] = std::max(strongest[edge.left], strength);
      strongest[edge.right] = std::max(strongest[edge.right], strength);
      candidates.push_back({strength, e});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
      return a.strength != b.strength ? a.strength > b.strength : a.edge < b.edge;
    });

    std::vector<unsigned> parent(points), componentSize(points, 1), degree(points, 0);
    std::vector<unsigned> first(points, invalid()), second(points, invalid());
    for (unsigned i = 0; i < points; ++i) parent[i] = i;
    auto root = [&](unsigned i) {
      unsigned r = i;
      while (parent[r] != r) r = parent[r];
      while (parent[i] != i) {
        const unsigned next = parent[i];
        parent[i] = r;
        i = next;
      }
      return r;
    };
    auto attach = [](unsigned& a, unsigned& b, unsigned neighbor) {
      if (a == invalid()) a = neighbor;
      else b = neighbor;
    };
    for (const auto& candidate : candidates) {
      const auto& edge = mesh.edges[candidate.edge];
      const unsigned i = edge.left, j = edge.right;
      // Require area/distance at least half of the strongest coupling at both ends.
      if (degree[i] == 2 || degree[j] == 2 || 4.0 * candidate.strength < std::max(strongest[i], strongest[j])) continue;
      unsigned a = root(i), b = root(j);
      if (a == b || componentSize[a] + componentSize[b] > maxLineLength) continue;
      if (componentSize[a] < componentSize[b]) std::swap(a, b);
      parent[b] = a;
      componentSize[a] += componentSize[b];
      attach(first[i], second[i], j);
      attach(first[j], second[j], i);
      ++degree[i];
      ++degree[j];
    }

    minLength = points;
    for (unsigned start = 0; start < points; ++start) {
      if (degree[start] > 1 || rowLine[start] != invalid()) continue;
      const unsigned line = offsets.size() - 1;
      unsigned previous = invalid(), current = start;
      while (current != invalid()) {
        rowLine[current] = line;
        rows.push_back(current);
        const unsigned next = first[current] != previous ? first[current] : second[current];
        previous = current;
        current = next;
      }
      const unsigned length = rows.size() - offsets.back();
      singletonLines += length == 1;
      minLength = std::min(minLength, length);
      maxLength = std::max(maxLength, length);
      offsets.push_back(rows.size());
    }

    const unsigned lines = offsets.size() - 1;
    // Color whole lines. Reorder line IDs so that the triangular tests in the
    // device kernel and the order used by the CPU reference agree.
    std::vector<unsigned> color(lines), used;
    for (unsigned line = 0; line < lines; ++line) {
      for (unsigned p = offsets[line]; p < offsets[line + 1]; ++p) {
        const unsigned i = rows[p];
        for (unsigned a = mesh.row[i]; a < mesh.row[i + 1]; ++a) {
          const int idx = mesh.incident[a];
          const auto& edge = mesh.edges[std::abs(idx) - 1];
          const unsigned j = idx > 0 ? edge.right : edge.left;
          if (j < points && rowLine[j] < line) used[color[rowLine[j]]] = line;
        }
      }
      unsigned c = 0;
      while (c < used.size() && used[c] == line) ++c;
      if (c == used.size()) used.push_back(line);
      color[line] = c;
    }
    std::vector<unsigned> permutation(lines);
    LuSgsLevelPattern::schedule(color, permutation, forwardOffsets);
    auto oldOffsets = std::move(offsets);
    auto oldRows = std::move(rows);
    offsets.assign(1, 0);
    rows.clear();
    rows.reserve(points);
    forward.resize(lines);
    backward.resize(lines);
    for (unsigned l = 0; l < lines; ++l) {
      const auto source = permutation[l];
      for (unsigned p = oldOffsets[source]; p < oldOffsets[source + 1]; ++p) {
        rows.push_back(oldRows[p]);
        rowLine[oldRows[p]] = l;
      }
      offsets.push_back(rows.size());
      forward[l] = l;
      backward[l] = lines - l - 1;
    }
    for (auto it = forwardOffsets.rbegin(); it != forwardOffsets.rend(); ++it) backwardOffsets.push_back(lines - *it);
  }

  unsigned lines() const { return offsets.size() - 1; }
  double meanLength() const { return lines() ? double(rows.size()) / lines() : 0.0; }

 private:
  static constexpr unsigned invalid() { return std::numeric_limits<unsigned>::max(); }
};

/// Read an oriented neighbor block and apply the same strong boundary rows as the matrix product.
template <int K, int D>
__device__ inline bool luSgsLineBlock(const View<D>& v, unsigned i, unsigned j, double* block) {
  for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
    const int idx = v.incident[a];
    const auto& edge = v.edges[abs(idx) - 1];
    if ((idx > 0 ? edge.right : edge.left) != j) continue;
    iluBlock<K>(v, i, a, block);
    return true;
  }
  return false;
}

/// Factor every complete line tridiagonal and reuse the diagonal inverse array for its pivots.
template <int K, int D>
__global__ void buildLUSGSLine(View<D> v, LuSgsLineView f, unsigned lines) {
  const unsigned line = blockIdx.x * blockDim.x + threadIdx.x;
  if (line >= lines) return;
  constexpr int B = K * K;
  for (unsigned p = f.offsets[line]; p < f.offsets[line + 1]; ++p) {
    const unsigned i = f.rows[p];
    double diagonal[B], block[B], product[B];
    for (int k = 0; k < B; ++k) diagonal[k] = v.diagonal[size_t(i) * B + k];
    if (p != f.offsets[line]) {
      const unsigned previous = f.rows[p - 1];
      if (!luSgsLineBlock<K>(v, i, previous, block) ||
          !luSgsLineBlock<K>(v, previous, i, product)) {
        atomicExch(&v.report->failed, 1);
        return;
      }
      double lowerTimesInverse[B];
      iluProduct<K>(block, v.inverse + size_t(previous) * B, lowerTimesInverse, false);
      iluProduct<K>(lowerTimesInverse, product, diagonal, true);
    }
    invert<K>(diagonal, v.inverse + size_t(i) * B, v.report);
  }
}

/*!
 * Apply one dependency level. With A_L denoting the complete tridiagonal line blocks,
 * forward solves (A_L+L)y=x and backward solves (A_L+U)z=A_L y.
 * Thus singleton lines reduce to ordinary point LU-SGS, while longer lines are direct solves.
 */
template <int K, bool Forward, int D>
__global__ void solveLUSGSLine(View<D> v, LuSgsLineView f, unsigned begin, unsigned end,
                               const double* x, double* z, double* work) {
  const size_t id = begin + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= end || v.krylov->done) return;
  constexpr int B = K * K;
  const unsigned line = (Forward ? f.forward : f.backward)[id];
  const unsigned first = f.offsets[line], last = f.offsets[line + 1];

  for (unsigned p = first; p < last; ++p) {
    const unsigned i = f.rows[p];
    double rhs[K]{}, transformed[K]{}, block[B];
    if constexpr (Forward) {
      for (int k = 0; k < K; ++k) rhs[k] = x[size_t(i) * K + k];
    }
    for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
      const int idx = v.incident[a];
      const auto& edge = v.edges[abs(idx) - 1];
      const unsigned j = idx > 0 ? edge.right : edge.left;
      if (j >= f.points || f.rowLine[j] == line || (Forward ? f.rowLine[j] > line : f.rowLine[j] < line)) continue;
      iluBlock<K>(v, i, a, block);
      multiplyAdd<K>(block, z + size_t(j) * K, -1.0, rhs);
    }
    if (p != first) {
      const unsigned previous = f.rows[p - 1];
      if (!luSgsLineBlock<K>(v, i, previous, block)) {
        atomicExch(&v.report->failed, 1);
        return;
      }
      multiplyAdd<K>(block, (Forward ? z : work) + size_t(previous) * K, -1.0, rhs);
    }
    multiplyAdd<K>(v.inverse + size_t(i) * B, rhs, 1.0, transformed);
    double* destination = Forward ? z : work;
    for (int k = 0; k < K; ++k) destination[size_t(i) * K + k] = transformed[k];
  }

  for (unsigned p = last; p-- > first;) {
    const unsigned i = f.rows[p];
    double* value = (Forward ? z : work) + size_t(i) * K;
    if (p + 1 != last) {
      const unsigned next = f.rows[p + 1];
      double block[B], product[K]{};
      if (!luSgsLineBlock<K>(v, i, next, block)) {
        atomicExch(&v.report->failed, 1);
        return;
      }
      multiplyAdd<K>(block, (Forward ? z : work) + size_t(next) * K, 1.0, product);
      multiplyAdd<K>(v.inverse + size_t(i) * B, product, -1.0, value);
    }
    if constexpr (!Forward)
      for (int k = 0; k < K; ++k) z[size_t(i) * K + k] += value[k];
  }
}
