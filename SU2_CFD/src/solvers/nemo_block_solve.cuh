/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Same point numbering, graph, dependencies and FP64 arithmetic as the
// one-thread-per-row reference. Parallelize *different* matrix entries.
// All dot products still traverse the species/momentum/energy columns in order.
namespace blocksolve {

template <unsigned nv>
__device__ inline double Entry(const double* a, const double* b, unsigned r, unsigned c) {
  double value = 0.;
#pragma unroll
  for (unsigned j = 0; j < nv; ++j) value += a[r * nv + j] * b[j * nv + c];
  return value;
}

// One CTA per point. Staging the pivot column before normalization avoids
// races between the read of a(r,k) and the thread eliminating this entry.
template <unsigned nv>
__global__ void Factor(Matrix<nv> mat, FactorView m, const unsigned* offsets, const unsigned* rows,
                       unsigned levels, int* invalid) {
  constexpr unsigned block = nv * nv;
  __shared__ double a[block], inv[block], lower[block], column[nv];
  const auto grid = cooperative_groups::this_grid();
  const unsigned t = threadIdx.x, r = t / nv, c = t % nv;
  const auto* row = m.row;
  for (unsigned l = 0; l < levels; ++l) {
    for (size_t pos = size_t(offsets[l]) + blockIdx.x; pos < offsets[l + 1]; pos += gridDim.x) {
      const size_t i = rows[pos];
      if (t < block) {
        a[t] = mat.diag[i * block + t];
        inv[t] = r == c;
        for (size_t p = row[i]; p < row[i + 1]; ++p) {
          const int id = m.entries[p].edge;
          double x = 0.;
          if (id) {
            x = mat.edgeJac[(size_t(abs(id) - 1) * 2 + (id > 0)) * block + t];
            if (id < 0) x = -x;
          }
          m.off[p * block + t] = x;
        }
      }
      __syncthreads();
      for (size_t p = row[i]; p < row[i + 1]; ++p) {
        const size_t j = m.entries[p].column;
        if (j >= i) break;
        if (t < block) lower[t] = Entry<nv>(m.off + p * block, mat.lu + j * block, r, c);
        __syncthreads();
        // Inner updates touch disjoint columns. Only this lane writes (r,c).
        if (t < block) {
          size_t k = p + 1;
          for (size_t q = row[j]; q < row[j + 1]; ++q) {
            const size_t col = m.entries[q].column;
            if (col <= j || col >= mat.owned) continue;
            while (k < row[i + 1] && m.entries[k].column < col) ++k;
            if (col == i)
              a[t] -= Entry<nv>(lower, m.off + q * block, r, c);
            else if (k < row[i + 1] && m.entries[k].column == col)
              m.off[k * block + t] -= Entry<nv>(lower, m.off + q * block, r, c);
          }
          m.off[p * block + t] = lower[t];
        }
        __syncthreads();
      }
      for (unsigned k = 0; k < nv; ++k) {
        if (t < nv) column[t] = a[t * nv + k];
        __syncthreads();
        const double pivot = column[k];
        if (pivot == 0. || !isfinite(pivot)) {
          if (t == 0) atomicExch(invalid, 2);
          if (t < block) inv[t] = r == c;
          break;
        }
        if (t < nv) {
          a[k * nv + t] /= pivot;
          inv[k * nv + t] /= pivot;
        }
        __syncthreads();
        if (t < block && r != k) {
          a[t] -= column[r] * a[k * nv + c];
          inv[t] -= column[r] * inv[k * nv + c];
        }
        __syncthreads();
      }
      if (t < block) mat.lu[i * block + t] = inv[t];
      __syncthreads();
    }
    if (l + 1 < levels) grid.sync();
  }
}

template <unsigned nv>
__host__ __device__ constexpr unsigned TileSize() { return nv <= 8 ? 8 : nv <= 16 ? 16 : 32; }

// A tile of lanes solves one block row. Padded lanes participate in all
// shuffles but never write. Avoid reversing the sum in the upper solve.
template <unsigned nv>
__device__ inline double Triangular(const double* lu, unsigned mask, unsigned lane, unsigned r, double b) {
  constexpr unsigned width = TileSize<nv>();
  double row[nv], x[nv];
#pragma unroll
  for (unsigned j = 0; j < nv; ++j) row[j] = lu[r * nv + j];
#pragma unroll
  for (unsigned j = 0; j + 1 < nv; ++j) {
    const double v = __shfl_sync(mask, b, j, width);
    if (lane > j) b -= row[j] * v;
  }
#pragma unroll
  for (int k = int(nv) - 1; k >= 0; --k) {
    if (int(lane) == k) {
#pragma unroll
      for (int j = k + 1; j < int(nv); ++j) b -= row[j] * x[j];
      b /= row[k];
    }
    x[k] = __shfl_sync(mask, b, k, width);
  }
  return b;
}

template <unsigned nv, bool forward, bool ilu>
__global__ void Apply(Matrix<nv> mat, FactorView m, const unsigned* offsets, const unsigned* rows,
                      unsigned levels, const double* rhs, double* z, const KrylovData* data) {
  if (data->done) return;
  const auto grid = cooperative_groups::this_grid();
  constexpr unsigned width = TileSize<nv>(), block = nv * nv;
  static_assert(nv <= 32 && threads % width == 0);
  const unsigned lane = threadIdx.x % width;
  const unsigned r = lane < nv ? lane : 0;
  const unsigned mask = (0xffffffffu >> (32 - width)) << ((threadIdx.x % 32) - lane);
  const size_t tile = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / width;
  const size_t stride = size_t(gridDim.x) * blockDim.x / width;
  for (unsigned pass = 0; pass < levels; ++pass) {
    const unsigned l = forward ? pass : levels - 1 - pass;
    for (size_t pos = offsets[l] + tile; pos < offsets[l + 1]; pos += stride) {
      const size_t i = rows[pos];
      double b;
      if constexpr (ilu) {
        b = (forward ? rhs : z)[i * nv + r];
        for (size_t p = m.row[i]; p < m.row[i + 1]; ++p) {
          const size_t col = m.entries[p].column;
          if (col >= mat.owned || (forward ? col >= i : col <= i)) continue;
          double value = 0.;
#pragma unroll
          for (unsigned k = 0; k < nv; ++k)
            value += m.off[p * block + r * nv + k] * z[col * nv + k];
          b -= value;
        }
        if constexpr (!forward) {
          double value = 0.;
#pragma unroll
          for (unsigned k = 0; k < nv; ++k)
            value += mat.lu[i * block + r * nv + k] * __shfl_sync(mask, b, k, width);
          b = value;
        }
      } else {
        double off = 0.;
        for (size_t p = mat.conn.offsets[i]; p < mat.conn.offsets[i + 1]; ++p) {
          const int id = mat.conn.incidence[p];
          const size_t edge = abs(id) - 1;
          const size_t col = id > 0 ? mat.edges[edge].right : mat.edges[edge].left;
          if (forward ? col >= i : col <= i) continue;
          const auto* x = col < mat.owned ? z + col * nv : mat.remote + (col - mat.owned) * nv;
          const auto* a = mat.edgeJac + (2 * edge + (id > 0)) * block;
          double value = 0.;
#pragma unroll
          for (unsigned k = 0; k < nv; ++k) value += a[r * nv + k] * x[k];
          off += id > 0 ? value : -value;
        }
        if constexpr (forward) {
          b = rhs[i * nv + r];
        } else {
          b = 0.;
#pragma unroll
          for (unsigned k = 0; k < nv; ++k) b += mat.diag[i * block + r * nv + k] * z[i * nv + k];
        }
        b = Triangular<nv>(mat.lu + i * block, mask, lane, r, b - off);
      }
      if constexpr (!forward) __syncwarp(mask);  // all reads of the unmodified z_i have completed
      if (lane < nv) z[i * nv + lane] = b;
    }
    if (pass + 1 < levels) grid.sync();
  }
}

// Limit the grid to the resident capacity of the specific kernel. A wider
// level uses a grid-stride loop. No inter-block spin-waits or device-wide
// host synchronizations are needed between levels.
template <class Kernel>
unsigned Capacity(Kernel fn, unsigned width, unsigned sms) {
  int blocks = 0;
  Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, width, 0), "cooperative occupancy");
  return blocks * sms;
}

template <class Kernel, class... Args>
void Launch(Kernel fn, unsigned grid, unsigned width, Args... values) {
  void* args[] = {static_cast<void*>(&values)...};
  Check(cudaLaunchCooperativeKernel(fn, grid, width, args, 0, nullptr), "cooperative block solver");
}

template <unsigned nv>
class Plan {
  static constexpr unsigned factorThreads = (nv * nv + 31) / 32 * 32;
  unsigned factorGrid = 0, solveGrid = 0, levels = 0;
  bool ilu = false;

 public:
  void Setup(Prec prec, unsigned depth, unsigned width) {
    if (prec != Prec::LUSGS && prec != Prec::ILU) return;
    const char* raw = std::getenv("SU2_NEMO_BLOCK_SOLVE");
    const std::string mode = raw ? raw : "AUTO";
    if (mode == "SERIAL") return;
    if (mode != "COOPERATIVE" && mode != "AUTO")
      throw std::runtime_error("SU2_NEMO_BLOCK_SOLVE must be AUTO, SERIAL or COOPERATIVE.");
    int device, cooperative, sms;
    Check(cudaGetDevice(&device), "current device");
    Check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device), "cooperative launch support");
    Check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    levels = depth;
    ilu = prec == Prec::ILU;
    if (cooperative) {
      const unsigned batches = (width - 1) / (threads / TileSize<nv>()) + 1;
      if (ilu) {
        factorGrid = std::min(width, Capacity(Factor<nv>, factorThreads, sms));
        solveGrid = std::min(batches, std::min(Capacity(Apply<nv, true, true>, threads, sms),
                                               Capacity(Apply<nv, false, true>, threads, sms)));
        if (!factorGrid) solveGrid = 0;
      } else {
        solveGrid = std::min(batches, std::min(Capacity(Apply<nv, true, false>, threads, sms),
                                               Capacity(Apply<nv, false, false>, threads, sms)));
      }
    }
    if (mode == "COOPERATIVE" && !solveGrid)
      throw std::runtime_error("Cooperative launch unavailable for the NEMO block solver on this device.");
  }

  bool Enabled() const { return solveGrid != 0; }

  void Build(Matrix<nv> mat, FactorView m, const unsigned* offsets, const unsigned* rows, int* invalid) const {
    Launch(Factor<nv>, factorGrid, factorThreads, mat, m, offsets, rows, levels, invalid);
  }

  template <class Exchange>
  void Solve(Matrix<nv> mat, FactorView m, const unsigned* offsets, const unsigned* rows, const double* rhs,
             double* z, const KrylovData* data, Exchange exchange) const {
    Launch(ilu ? Apply<nv, true, true> : Apply<nv, true, false>, solveGrid, threads, mat, m, offsets, rows, levels, rhs, z, data);
    if (!ilu) exchange();
    Launch(ilu ? Apply<nv, false, true> : Apply<nv, false, false>, solveGrid, threads, mat, m, offsets, rows, levels, rhs, z, data);
  }
};

}  // namespace blocksolve
