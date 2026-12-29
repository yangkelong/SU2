/*!
 * \file su2_ilu.cuh
 * \brief Multicolor block ILU(0) on each partition's owned submatrix.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

struct IluEntry {
  unsigned column, incident;
};
struct IluView {
  const unsigned *order, *row, *split;
  const IluEntry* entry;
  double* factors;
};

/*--- Build a symmetric permutation once. Only local edges belong to the
 * preconditioner. The original operator retains all off-partition blocks. ---*/
struct IluPattern {
  std::vector<unsigned> order, offsets, row, split;
  std::vector<IluEntry> entry;

  IluPattern(const Mesh& mesh, unsigned points) : order(points), row(points + 1), split(points) {
    std::vector<unsigned> color(points), used;
    entry.reserve(mesh.row[points]);
    for (unsigned i = 0; i < points; ++i) {
      for (unsigned a = mesh.row[i]; a < mesh.row[i + 1]; ++a) {
        const int idx = mesh.incident[a];
        const auto& edge = mesh.edges[std::abs(idx) - 1];
        const auto j = idx > 0 ? edge.right : edge.left;
        if (j >= points) continue;
        entry.push_back({j, a});
        if (j < i) used[color[j]] = i;
      }
      row[i + 1] = entry.size();
      unsigned c = 0;
      while (c < used.size() && used[c] == i) ++c;
      if (c == used.size()) used.push_back(i);
      color[i] = c;
    }
    offsets.resize(used.size() + 1);
    for (auto c : color) ++offsets[c + 1];
    for (unsigned c = 1; c < offsets.size(); ++c) offsets[c] += offsets[c - 1];
    auto next = offsets;
    for (unsigned i = 0; i < points; ++i) {
      order[next[color[i]]++] = i;
      std::sort(entry.begin() + row[i], entry.begin() + row[i + 1], [&](IluEntry a, IluEntry b) {
        if (color[a.column] != color[b.column]) return color[a.column] < color[b.column];
        return a.column < b.column;
      });
      unsigned a = row[i];
      while (a < row[i + 1] && color[entry[a].column] < color[i]) ++a;
      split[i] = a;
    }
  }
};

/*--- Form exactly the off-diagonal block used in applyMatrix or
 * applyTurbulence, including the strong constraints on the receiving row. ---*/
template <int K, int D>
__device__ inline void iluBlock(const View<D>& v, size_t i, size_t a, double* block) {
  constexpr int B = K * K;
  // ILU, all scalar LU-SGS schedules and AmgX pack directed blocks here.
  // Only the row owner controls the constraint, never the column.
  if (v.overset && v.overset[i]) {
    for (int k = 0; k < B; ++k) block[k] = 0.0;
    return;
  }
  if constexpr (K == D + 2) {
    const int idx = v.incident[a];
    const auto* src = (idx > 0 ? v.right : v.left) + size_t(abs(idx) - 1) * B;
    for (int k = 0; k < B; ++k) block[k] = idx > 0 ? src[k] : -src[k];
  } else {
    for (int k = 0; k < B; ++k) block[k] = v.left[a * B + k];
  }
  for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
    const auto& face = v.faces[j];
    if (face.passive) {
      for (int k = 0; k < B; ++k) block[k] = 0;
    } else if constexpr (K == D + 2) {
      if (face.noSlip) {
        for (int k = K; k < K * (D + 1); ++k) block[k] = 0;
      } else if (face.wall) {
        for (int k = 0; k < K; ++k) {
          double normal = 0;
          for (int d = 0; d < D; ++d) normal += face.unit[d] * block[(d + 1) * K + k];
          for (int d = 0; d < D; ++d) block[(d + 1) * K + k] -= face.unit[d] * normal;
        }
      }
    }
  }
}

template <int K>
__device__ inline void iluProduct(const double* a, const double* b, double* out, bool subtract) {
  for (int r = 0; r < K; ++r)
    for (int c = 0; c < K; ++c) {
      double x = 0;
      for (int k = 0; k < K; ++k) x += a[r * K + k] * b[k * K + c];
      out[r * K + c] = subtract ? out[r * K + c] - x : x;
    }
}

/*--- A kernel boundary separates colors. Rows of the same color have no
 * common edge. Updates to positions outside the original pattern are dropped. ---*/
template <int K, int D>
__global__ void factorILU(View<D> v, IluView f, unsigned begin, unsigned end) {
  const size_t id = begin + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= end) return;
  constexpr int B = K * K;
  const size_t i = f.order[id];
  double diag[B], lower[B];
  for (int k = 0; k < B; ++k) diag[k] = v.diagonal[i * B + k];
  for (size_t a = f.row[i]; a < f.row[i + 1]; ++a)
    iluBlock<K>(v, i, f.entry[a].incident, f.factors + a * B);
  for (size_t a = f.row[i]; a < f.split[i]; ++a) {
    const size_t j = f.entry[a].column;
    iluProduct<K>(f.factors + a * B, v.inverse + j * B, lower, false);
    for (int k = 0; k < B; ++k) f.factors[a * B + k] = lower[k];
    for (size_t b = f.split[j]; b < f.row[j + 1]; ++b) {
      const auto col = f.entry[b].column;
      if (col == i) {
        iluProduct<K>(lower, f.factors + b * B, diag, true);
        continue;
      }
      for (size_t c = a + 1; c < f.row[i + 1]; ++c)
        if (f.entry[c].column == col) {
          iluProduct<K>(lower, f.factors + b * B, f.factors + c * B, true);
          break;
        }
    }
  }
  invert<K>(diag, v.inverse + i * B, v.report);
}

template <int K, bool Forward, int D>
__global__ void solveILU(View<D> v, IluView f, unsigned begin, unsigned end, const double* x, double* z) {
  const size_t id = begin + size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= end || v.krylov->done) return;
  const size_t i = f.order[id];
  double y[K], result[K]{};
  for (int k = 0; k < K; ++k) y[k] = (Forward ? x : z)[i * K + k];
  const unsigned last = Forward ? f.split[i] : f.row[i + 1];
  for (size_t a = Forward ? f.row[i] : f.split[i]; a < last; ++a)
    multiplyAdd<K>(f.factors + a * K * K, z + size_t(f.entry[a].column) * K, -1.0, y);
  if constexpr (!Forward) multiplyAdd<K>(v.inverse + i * K * K, y, 1.0, result);
  for (int k = 0; k < K; ++k) z[i * K + k] = Forward ? y[k] : result[k];
}
