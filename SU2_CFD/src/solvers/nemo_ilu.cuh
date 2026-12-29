/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// The scalar CPU reference eliminates in point order. Store sorted row
// indices once and reuse the LU-SGS dependency levels, without recoloring.
struct FactorEntry {
  unsigned column;
  int edge;
};
struct FactorView {
  const FactorEntry* entries;
  const size_t* row;
  double* off;
};
inline std::vector<FactorEntry> FactorPattern(const Mesh& mesh, bool enabled) {
  if (!enabled) return {};
  if (!mesh.fillOffsets.empty()) {
    std::vector<FactorEntry> entries(mesh.fillColumns.size());
    for (size_t i = 0; i < mesh.owned; ++i) {
      const auto start = mesh.fillColumns.begin() + mesh.fillOffsets[i];
      const auto end = mesh.fillColumns.begin() + mesh.fillOffsets[i+1];
      for (size_t p = mesh.fillOffsets[i]; p < mesh.fillOffsets[i+1]; ++p) entries[p] = {mesh.fillColumns[p], 0};
      for (size_t p = mesh.offsets[i]; p < mesh.offsets[i+1]; ++p) {
        const int id = mesh.incidence[p];
        const auto& edge = mesh.edges[std::abs(id) - 1];
        const unsigned col = id > 0 ? edge.right : edge.left;
        if (col >= mesh.owned) continue;
        const auto pos = std::lower_bound(start, end, col);
        if (pos == end || *pos != col) throw std::runtime_error("Missing original edge in ILU(k) pattern.");
        entries[pos - mesh.fillColumns.begin()].edge = id;
      }
    }
    return entries;
  }
  std::vector<FactorEntry> entries(mesh.incidence.size());
  for (size_t i = 0; i < mesh.owned; ++i) {
    for (size_t p = mesh.offsets[i]; p < mesh.offsets[i + 1]; ++p) {
      const int id = mesh.incidence[p];
      const auto& edge = mesh.edges[std::abs(id) - 1];
      entries[p] = {id > 0 ? edge.right : edge.left, id};
    }
    std::sort(entries.begin() + mesh.offsets[i], entries.begin() + mesh.offsets[i + 1],
              [](const FactorEntry& a, const FactorEntry& b) { return a.column < b.column; });
  }
  return entries;
}

template <unsigned nv>
__device__ inline void BlockProduct(const double* a, const double* b, double* c, bool subtract) {
  for (unsigned r = 0; r < nv; ++r)
    for (unsigned k = 0; k < nv; ++k) {
      double x = 0;
      for (unsigned j = 0; j < nv; ++j) x += a[r * nv + j] * b[j * nv + k];
      if (subtract) c[r * nv + k] -= x;
      else c[r * nv + k] = x;
    }
}

template <unsigned nv>
__device__ void InvertBlock(double* a, double* inverse, int* invalid) {
  for (unsigned k = 0; k < nv * nv; ++k) inverse[k] = k % (nv + 1) == 0;
  for (unsigned k = 0; k < nv; ++k) {
    const double pivot = a[k * nv + k];
    if (!isfinite(pivot) || pivot == 0) {
      atomicExch(invalid, 2);
      return;
    }
    for (unsigned j = 0; j < nv; ++j) {
      a[k * nv + j] /= pivot;
      inverse[k * nv + j] /= pivot;
    }
    for (unsigned r = 0; r < nv; ++r) {
      if (r == k) continue;
      const double factor = a[r * nv + k];
      for (unsigned j = 0; j < nv; ++j) {
        a[r * nv + j] -= factor * a[k * nv + j];
        inverse[r * nv + j] -= factor * inverse[k * nv + j];
      }
    }
  }
}

template <unsigned nv>
__global__ void BuildFactors(Matrix<nv> mat, FactorView m, const unsigned* offsets, const unsigned* rows,
                             unsigned start, unsigned stop, int* invalid) {
  constexpr size_t block = nv * nv;
  const auto* row = m.row;
  for (unsigned l = start; l < stop; ++l) {
    const size_t idx = size_t(offsets[l]) + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < offsets[l + 1]) {
      const size_t i = rows[idx];
      double a[block], lower[block];
      for (unsigned t = 0; t < block; ++t) a[t] = mat.diag[i * block + t];
      for (size_t p = row[i]; p < row[i + 1]; ++p) {
        const int id = m.entries[p].edge;
        if (!id) {
          for (unsigned t = 0; t < block; ++t) m.off[p * block + t] = 0.;
          continue;
        }
        const auto* source = mat.edgeJac + (size_t(abs(id) - 1) * 2 + (id > 0)) * block;
        for (unsigned t = 0; t < block; ++t) m.off[p * block + t] = id > 0 ? source[t] : -source[t];
      }
      for (size_t p = row[i]; p < row[i + 1]; ++p) {
        const size_t j = m.entries[p].column;
        if (j >= i) break;
        BlockProduct<nv>(m.off + p * block, mat.lu + j * block, lower, false);
        size_t k = p + 1;
        for (size_t q = row[j]; q < row[j + 1]; ++q) {
          const size_t col = m.entries[q].column;
          if (col <= j || col >= mat.owned) continue;
          // Row intersections only: never create a new nonzero.
          while (k < row[i + 1] && m.entries[k].column < col) ++k;
          if (col == i)
            BlockProduct<nv>(lower, m.off + q * block, a, true);
          else if (k < row[i + 1] && m.entries[k].column == col)
            BlockProduct<nv>(lower, m.off + q * block, m.off + k * block, true);
        }
        for (unsigned t = 0; t < block; ++t) m.off[p * block + t] = lower[t];
      }
      InvertBlock<nv>(a, mat.lu + i * block, invalid);
    }
    __syncthreads();
  }
}

template <unsigned nv, bool forward>
__global__ void ApplyFactors(Matrix<nv> mat, FactorView m, const unsigned* offsets, const unsigned* rows,
                             unsigned start, unsigned stop, const double* rhs, double* z, const KrylovData* data) {
  if (data->done) return;
  constexpr size_t block = nv * nv;
  for (unsigned iter = start; iter < stop; ++iter) {
    const unsigned l = forward ? iter : stop - 1 - (iter - start);
    const size_t idx = size_t(offsets[l]) + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < offsets[l + 1]) {
      const size_t i = rows[idx];
      double x[nv];
      for (unsigned r = 0; r < nv; ++r) x[r] = (forward ? rhs : z)[i * nv + r];
      for (size_t p = m.row[i]; p < m.row[i + 1]; ++p) {
        const size_t col = m.entries[p].column;
        if (col >= mat.owned || (forward ? col >= i : col <= i)) continue;
        for (unsigned r = 0; r < nv; ++r) {
          double y = 0;
          for (unsigned k = 0; k < nv; ++k) y += m.off[p * block + r * nv + k] * z[col * nv + k];
          x[r] -= y;
        }
      }
      for (unsigned r = 0; r < nv; ++r) {
        double y = 0;
        if constexpr (!forward)
          for (unsigned k = 0; k < nv; ++k) y += mat.lu[i * block + r * nv + k] * x[k];
        z[i * nv + r] = forward ? x[r] : y;
      }
    }
    __syncthreads();
  }
}

template <unsigned nv>
__global__ void Jacobi(size_t n, const double* lu, const double* rhs, double* z, const KrylovData* data,
                       const unsigned char* onLine = nullptr) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || data->done || (onLine && onLine[i])) return;
  lu += i * nv * nv;
  double x[nv];
  for (unsigned r = 0; r < nv; ++r) {
    x[r] = rhs[i * nv + r];
    for (unsigned j = 0; j < r; ++j) x[r] -= lu[r * nv + j] * x[j];
  }
  for (int r = int(nv) - 1; r >= 0; --r) {
    for (unsigned j = r + 1; j < nv; ++j) x[r] -= lu[r * nv + j] * x[j];
    z[i * nv + r] = x[r] /= lu[r * nv + r];
  }
}
