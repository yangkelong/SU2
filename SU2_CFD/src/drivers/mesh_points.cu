/*!
 * \file mesh_points.cu
 * \brief GPU construction of deterministic point-to-cell and point-to-point CSR.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "mesh_points.hpp"

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <memory>

namespace su2gpu {
namespace detail {
namespace {

constexpr int threads = 256;
int blocks(int size) { return 1 + (size - 1) / threads; }

struct CudaFree {
  void operator()(void* ptr) const { cudaFree(ptr); }
};

struct AllocationError {};

template <typename T>
std::unique_ptr<T, CudaFree> Allocate(size_t count) {
  T* p = nullptr;
  if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) throw AllocationError{};
  return std::unique_ptr<T, CudaFree>(p);
}

__global__ void Count(const uint32_t* corners, int nCorners, int* counts) {
  const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < nCorners) atomicAdd(counts + corners[k], 1);
}

__global__ void Scatter(const uint32_t* corners, int nCorners, int* cursor, int* slots) {
  const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < nCorners) slots[atomicAdd(cursor + corners[k], 1)] = k;
}

__global__ void MakeRows(const uint32_t* corners, int nPoints, const int* offsets, int* slots,
                         uint32_t* scratch, uint32_t* counts, int* invalid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nPoints) return;
  const auto start = offsets[i];
  const int count = offsets[i + 1] - start;
  if (count < 1 || count > 128) {
    atomicExch(invalid, 1);
    return;
  }
  // Atomic scatter order is unspecified. Sorting corner indices restores
  // exactly the input cell order for each point before extracting neighbors.
  auto* row = slots + start;
  for (int k = 1; k < count; ++k) {
    const int slot = row[k];
    int j = k;
    while (j && row[j - 1] > slot) {
      row[j] = row[j - 1];
      --j;
    }
    row[j] = slot;
  }
  counts[i] = MakeNeighborRow(corners, row, count, scratch + 3 * start);
}

__global__ void Compact(int nPoints, const int* cells, const uint32_t* scratch, const uint32_t* offsets,
                        uint32_t* neighbors) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nPoints) return;
  const auto* row = scratch + 3 * cells[i];
  for (auto j = offsets[i]; j < offsets[i + 1]; ++j) neighbors[j] = row[j - offsets[i]];
}

template <typename T>
bool Scan(T* values, int n) {
  size_t bytes = 0;
  if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, values, values, n) != cudaSuccess) return false;
  auto temp = Allocate<unsigned char>(bytes);
  return cub::DeviceScan::ExclusiveSum(temp.get(), bytes, values, values, n) == cudaSuccess;
}

template <typename T>
bool Download(T* dest, const T* src, size_t count) {
  return cudaMemcpy(dest, src, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace

bool BuildDeviceGraph(const uint32_t* corners, int nPoints, int nCorners, PointGraph graph) {
  try {
    const auto rows = nPoints + 1;
    auto input = Allocate<uint32_t>(nCorners);
    auto incidence = Allocate<int>(nCorners);
    auto cells = Allocate<int>(rows);
    auto cursor = Allocate<int>(nPoints);
    auto points = Allocate<uint32_t>(rows);
    auto scratch = Allocate<uint32_t>(3 * nCorners);
    auto invalid = Allocate<int>(1);
    if (cudaMemcpy(input.get(), corners, nCorners * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(cells.get(), 0, rows * sizeof(int)) != cudaSuccess ||
        cudaMemset(points.get(), 0, rows * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(invalid.get(), 0, sizeof(int)) != cudaSuccess) return false;
    Count<<<blocks(nCorners), threads>>>(input.get(), nCorners, cells.get());
    if (cudaGetLastError() != cudaSuccess || !Scan(cells.get(), rows) ||
        cudaMemcpy(cursor.get(), cells.get(), nPoints * sizeof(int), cudaMemcpyDeviceToDevice) != cudaSuccess)
      return false;
    Scatter<<<blocks(nCorners), threads>>>(input.get(), nCorners, cursor.get(), incidence.get());
    if (cudaGetLastError() != cudaSuccess) return false;
    MakeRows<<<blocks(nPoints), threads>>>(input.get(), nPoints, cells.get(), incidence.get(), scratch.get(),
                                          points.get(), invalid.get());
    int failed = 0;
    if (cudaGetLastError() != cudaSuccess || !Download(&failed, invalid.get(), 1) || failed ||
        !Scan(points.get(), rows) || !Download(graph.offsets, points.get(), rows)) return false;
    input.reset();
    cursor.reset();
    const auto nnz = graph.offsets[nPoints];
    if (!nnz || nnz > 3u * nCorners) return false;
    auto neighbors = Allocate<uint32_t>(nnz);
    Compact<<<blocks(nPoints), threads>>>(nPoints, cells.get(), scratch.get(), points.get(), neighbors.get());
    return cudaGetLastError() == cudaSuccess && Download(graph.neighbors, neighbors.get(), nnz) &&
           Download(graph.cellOffsets, cells.get(), rows) && Download(graph.cells, incidence.get(), nCorners);
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  }
}

}  // namespace detail
}  // namespace su2gpu
