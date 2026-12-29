/*!
 * \file mesh_faces.cu
 * \brief CUDA matching of triangular and quadrilateral cell faces.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "mesh_faces.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace su2gpu {
namespace {

constexpr std::uint32_t kNoNode = std::numeric_limits<std::uint32_t>::max();
constexpr unsigned kThreads = 256;
constexpr std::size_t kAlignment = 256;

struct FaceKey {
  std::uint32_t node[4];
};

struct DeviceAllocation {
  void* pointer = nullptr;
  ~DeviceAllocation() { if (pointer) cudaFree(pointer); }
  DeviceAllocation() = default;
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
};

bool CheckedAdd(std::size_t& value, std::size_t increment) {
  if (increment > std::numeric_limits<std::size_t>::max() - value) return false;
  value += increment;
  return true;
}

bool Reserve(std::size_t& total, std::size_t bytes, std::size_t& offset) {
  const std::size_t remainder = total % kAlignment;
  if (remainder != 0 && !CheckedAdd(total, kAlignment - remainder)) return false;
  offset = total;
  return CheckedAdd(total, bytes);
}

unsigned GridSize(std::uint32_t count) {
  const std::uint32_t blocks = (count - 1) / kThreads + 1;
  return static_cast<unsigned>(std::min<std::uint32_t>(blocks, 65535));
}

__global__ void BuildKeys(FaceKey* keys, std::uint32_t* order, std::int32_t* neighbors, int* error,
                          std::uint32_t count) {
  const std::uint32_t stride = static_cast<std::uint32_t>(blockDim.x) * gridDim.x;
  for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    FaceKey key = keys[i];

    for (unsigned a = 1; a < 4; ++a) {
      const std::uint32_t value = key.node[a];
      unsigned b = a;
      while (b > 0 && key.node[b - 1] > value) {
        key.node[b] = key.node[b - 1];
        --b;
      }
      key.node[b] = value;
    }

    if (key.node[2] == kNoNode) atomicExch(error, 1);
    const unsigned node_count = key.node[3] == kNoNode ? 3 : 4;
    for (unsigned node = 1; node < node_count; ++node) {
      if (key.node[node - 1] == key.node[node]) atomicExch(error, 1);
    }

    keys[i] = key;
    order[i] = i;
    neighbors[i] = -1;
  }
}

__global__ void GatherColumn(const FaceKey* keys, const std::uint32_t* order, std::uint32_t* column,
                             unsigned component, std::uint32_t count) {
  const std::uint32_t stride = static_cast<std::uint32_t>(blockDim.x) * gridDim.x;
  for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    column[i] = keys[order[i]].node[component];
  }
}

__device__ bool SameKey(const FaceKey& a, const FaceKey& b) {
  return a.node[0] == b.node[0] && a.node[1] == b.node[1] && a.node[2] == b.node[2] &&
         a.node[3] == b.node[3];
}

__global__ void PairSortedFaces(const FaceKey* keys, const std::uint32_t* order, std::int32_t* neighbors,
                                int* error, std::uint32_t count) {
  const std::uint32_t stride = static_cast<std::uint32_t>(blockDim.x) * gridDim.x;
  for (std::uint32_t i = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const std::uint32_t face = order[i];
    const bool same_previous = i > 0 && SameKey(keys[face], keys[order[i - 1]]);
    const bool same_next = i + 1 < count && SameKey(keys[face], keys[order[i + 1]]);

    if (same_previous && same_next) {
      atomicExch(error, 1);
      continue;
    }
    if (same_previous) neighbors[face] = static_cast<std::int32_t>(order[i - 1]);
    if (same_next) neighbors[face] = static_cast<std::int32_t>(order[i + 1]);
  }
}

}  // namespace

bool MatchFaceBatch(const FaceBatch& batch) noexcept {
  const std::uint32_t count = batch.face_count;
  if (count == 0) return true;
  if (batch.nodes == nullptr || batch.neighbor_faces == nullptr ||
      count > static_cast<std::uint32_t>(std::numeric_limits<int>::max()) ||
      count > std::numeric_limits<std::size_t>::max() / (4 * sizeof(std::uint32_t))) {
    return false;
  }

  const int item_count = static_cast<int>(count);
  cub::DoubleBuffer<std::uint32_t> query_keys(nullptr, nullptr);
  cub::DoubleBuffer<std::uint32_t> query_values(nullptr, nullptr);
  std::size_t temporary_bytes = 0;
  if (cub::DeviceRadixSort::SortPairs(nullptr, temporary_bytes, query_keys, query_values, item_count) !=
      cudaSuccess) {
    return false;
  }

  const std::size_t face_bytes = static_cast<std::size_t>(count) * sizeof(FaceKey);
  const std::size_t index_bytes = static_cast<std::size_t>(count) * sizeof(std::uint32_t);
  std::size_t total = 0;
  std::size_t face_offset = 0, key_offset = 0, key_alternate_offset = 0, value_offset = 0;
  std::size_t value_alternate_offset = 0, neighbor_offset = 0, error_offset = 0, temporary_offset = 0;
  if (!Reserve(total, face_bytes, face_offset) || !Reserve(total, index_bytes, key_offset) ||
      !Reserve(total, index_bytes, key_alternate_offset) || !Reserve(total, index_bytes, value_offset) ||
      !Reserve(total, index_bytes, value_alternate_offset) || !Reserve(total, index_bytes, neighbor_offset) ||
      !Reserve(total, sizeof(int), error_offset) || !Reserve(total, temporary_bytes, temporary_offset)) {
    return false;
  }

  DeviceAllocation allocation;
  if (cudaMalloc(&allocation.pointer, total) != cudaSuccess) {
    cudaGetLastError();  // Clear a recoverable allocation error before the CPU fallback.
    return false;
  }
  char* base = static_cast<char*>(allocation.pointer);
  FaceKey* keys = reinterpret_cast<FaceKey*>(base + face_offset);
  cub::DoubleBuffer<std::uint32_t> sort_keys(reinterpret_cast<std::uint32_t*>(base + key_offset),
                                             reinterpret_cast<std::uint32_t*>(base + key_alternate_offset));
  cub::DoubleBuffer<std::uint32_t> sort_values(
      reinterpret_cast<std::uint32_t*>(base + value_offset),
      reinterpret_cast<std::uint32_t*>(base + value_alternate_offset));
  std::int32_t* neighbors = reinterpret_cast<std::int32_t*>(base + neighbor_offset);
  int* error = reinterpret_cast<int*>(base + error_offset);
  void* temporary = base + temporary_offset;

  if (cudaMemcpy(keys, batch.nodes, face_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(error, 0, sizeof(int)) != cudaSuccess) {
    return false;
  }

  const unsigned blocks = GridSize(count);
  BuildKeys<<<blocks, kThreads>>>(keys, sort_values.Current(), neighbors, error, count);
  if (cudaGetLastError() != cudaSuccess) return false;

  /* Stable least-significant-column passes produce the full lexicographic order. */
  for (int component = 3; component >= 0; --component) {
    GatherColumn<<<blocks, kThreads>>>(keys, sort_values.Current(), sort_keys.Current(),
                                       static_cast<unsigned>(component), count);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cub::DeviceRadixSort::SortPairs(temporary, temporary_bytes, sort_keys, sort_values, item_count) !=
        cudaSuccess) {
      return false;
    }
  }

  PairSortedFaces<<<blocks, kThreads>>>(keys, sort_values.Current(), neighbors, error, count);
  if (cudaGetLastError() != cudaSuccess) return false;

  int host_error = 0;
  if (cudaMemcpy(&host_error, error, sizeof(host_error), cudaMemcpyDeviceToHost) != cudaSuccess || host_error != 0) {
    return false;
  }
  return cudaMemcpy(batch.neighbor_faces, neighbors, index_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace su2gpu
