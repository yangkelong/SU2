/*!
 * \file wall_query.cu
 * \brief Double precision closest-wall queries using CUDA and cuBQL.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "wall_types.hpp"
#include "wall_timing.cuh"
#include "wall_distance.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

// cuBQL includes its builder from bvh.h. Set up the error policy and
// instantiate the GPU builder before the first inclusion of that header.
#include "cuBQL/math/common.h"
#undef CUBQL_RAISE
#define CUBQL_RAISE(MSG) throw std::runtime_error(MSG)
#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include "wall_search.hpp"
#undef CUBQL_GPU_BUILDER_IMPLEMENTATION
#undef CUBQL_RAISE

namespace su2wall {
namespace {

using BVH = cuBQL::BinaryBVH<double, 3>;
using Box = cuBQL::box_t<double, 3>;

constexpr unsigned int kThreadsPerBlock = 256;

void CheckCuda(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

class DeviceAllocations final : public cuBQL::GpuMemoryResource {
 public:
  explicit DeviceAllocations(int device) {
#if CUDART_VERSION >= 11020
    int supported = 0;
    CheckCuda(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device));
    streamOrdered_ = supported != 0;
#else
    (void)device;
#endif
  }

  void malloc(void** ptr, std::size_t size, cudaStream_t stream) override {
    if (ptr == nullptr) throw std::runtime_error("Invalid CUDA allocation target");
    *ptr = nullptr;
    if (size == 0) return;

    void* allocation = nullptr;
    CheckCuda(Allocate(&allocation, size, stream));
    try {
      allocations_.insert(allocation);
    } catch (...) {
      Release(allocation, stream);
      throw;
    }
    *ptr = allocation;
  }

  void free(void* ptr, cudaStream_t stream) override {
    if (ptr == nullptr) return;
    const auto it = allocations_.find(ptr);
    if (it == allocations_.end()) throw std::runtime_error("Unknown CUDA allocation");
    CheckCuda(Release(ptr, stream));
    allocations_.erase(it);
  }

  // Close has already waited for all uses, including the last D2H copy.
  // cudaFree can release completed stream-ordered allocations as well.
  bool Clear() noexcept {
    bool success = true;
    for (void* allocation : allocations_) {
      if (cudaFree(allocation) != cudaSuccess) success = false;
    }
    allocations_.clear();
    return success;
  }

 private:
  // cuBQL frees scratch buffers between build kernels. Order those releases
  // on the device's own stream without changing shared memory-pool settings.
  cudaError_t Allocate(void** ptr, std::size_t bytes, cudaStream_t stream) const {
#if CUDART_VERSION >= 11020
    if (streamOrdered_) return cudaMallocAsync(ptr, bytes, stream);
#endif
    return cudaMalloc(ptr, bytes);
  }

  cudaError_t Release(void* ptr, cudaStream_t stream) const {
#if CUDART_VERSION >= 11020
    if (streamOrdered_) return cudaFreeAsync(ptr, stream);
#endif
    return cudaFree(ptr);
  }

#if CUDART_VERSION >= 11020
  bool streamOrdered_ = false;
#endif
  std::unordered_set<void*> allocations_;
};

// One device-local AABB per original face. The builder leaves the input
// array unchanged, so the query can reuse it for the ADT tie-breaking keys.
__global__ void BuildBoxes(const Face* faces, int count, Box* boxes) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned int>(count)) return;
  double lo[3], hi[3];
  Bounds(faces[i], lo, hi);
  for (int d = 0; d < 3; ++d) {
    boxes[i].lower[d] = lo[d];
    boxes[i].upper[d] = hi[d];
  }
}

template <bool Resident>
__global__ void QueryKernel(BVH bvh, const Face* faces, const Box* boxes, const double* xyz, std::size_t count,
                            Hit* hits, double* distance, bool merge) {
  const std::size_t first = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

  for (std::size_t i = first; i < count; i += stride) {
    const double* point = xyz + 3 * i;
    Hit hit;
    NearestFace(bvh, faces, boxes, point, hit);
    if constexpr (Resident) {
      // Nearest-face ID is local to this thread, for resolving distance ties only.
      if (!merge || hit.distance < distance[i]) distance[i] = hit.distance;
    } else {
      hits[i] = hit;
    }
  }
}

class DeviceSession {
 public:
  explicit DeviceSession(int device, cudaStream_t stream = nullptr)
      : stream_(stream), ownsStream_(stream == nullptr), allocations_(device) {}

  bool Enqueue(const Face* faces, int nFaces, const double* xyz,
               std::size_t first, std::size_t count, Hit* hits, double* distance = nullptr, bool merge = false) {
    if (count == 0) return true;

    if (ownsStream_) CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));

    Face* deviceFaces = Allocate<Face>(static_cast<std::size_t>(nFaces));
    Box* deviceBoxes = Allocate<Box>(static_cast<std::size_t>(nFaces));
    timing_.Mark(stream_, nullptr);
    CheckCuda(cudaMemcpyAsync(deviceFaces, faces, static_cast<std::size_t>(nFaces) * sizeof(Face),
                              cudaMemcpyHostToDevice, stream_));
    timing_.Mark(stream_, "faces_h2d");
    const auto boxBlocks = (static_cast<unsigned int>(nFaces) + kThreadsPerBlock - 1) / kThreadsPerBlock;
    BuildBoxes<<<boxBlocks, kThreadsPerBlock, 0, stream_>>>(deviceFaces, nFaces, deviceBoxes);
    CheckCuda(cudaPeekAtLastError());

    timing_.Mark(stream_, "aabb");
    BVH bvh;
    cuBQL::gpuBuilder(bvh, deviceBoxes, static_cast<uint32_t>(nFaces), cuBQL::BuildConfig(), stream_,
                      allocations_);
    // The builder sets maxDepth on the host. Its remaining device work
    // (refit) precedes the query on this same stream.
    CheckCuda(cudaPeekAtLastError());

    timing_.Mark(stream_, "bvh_build_refit");
    if (bvh.nodes == nullptr || bvh.primIDs == nullptr || bvh.numNodes == 0 ||
        !SafeDepth(bvh.maxDepth)) {
      std::fprintf(stderr, "cuBQL invalid BVH: nodes=%p primIDs=%p numNodes=%u maxDepth=%u\n",
                   static_cast<void*>(bvh.nodes), static_cast<void*>(bvh.primIDs), bvh.numNodes, bvh.maxDepth);
      return false;
    }

    // Query the entire device-local slice in one launch. The grid-stride
    // loop in QueryKernel also covers slices larger than the grid limit.
    const auto blocks = static_cast<unsigned int>(
        std::min<std::size_t>(1 + (count - 1) / kThreadsPerBlock, std::numeric_limits<int>::max()));
    if (distance) {
      QueryKernel<true><<<blocks, kThreadsPerBlock, 0, stream_>>>(bvh, deviceFaces, deviceBoxes, xyz, count,
                                                                 nullptr, distance, merge);
      CheckCuda(cudaPeekAtLastError());
      timing_.Mark(stream_, "resident_query");
    } else {
      double* devicePoints = Allocate<double>(3 * count);
      Hit* deviceHits = Allocate<Hit>(count);
      CheckCuda(cudaMemcpyAsync(devicePoints, xyz + 3 * first, 3 * count * sizeof(double),
                                cudaMemcpyHostToDevice, stream_));
      timing_.Mark(stream_, "verify_points_h2d");
      QueryKernel<false><<<blocks, kThreadsPerBlock, 0, stream_>>>(bvh, deviceFaces, deviceBoxes, devicePoints, count,
                                                                  deviceHits, nullptr, false);
      CheckCuda(cudaPeekAtLastError());
      timing_.Mark(stream_, "verify_query");
      CheckCuda(cudaMemcpyAsync(hits + first, deviceHits, count * sizeof(Hit), cudaMemcpyDeviceToHost, stream_));
      timing_.Mark(stream_, "verify_hits_d2h");
    }
    return true;
  }

  bool Close() noexcept {
    bool success = true;
    // One completion point for queued work on both success and error paths.
    // Detect asynchronous execution errors before publishing any host hits.
    if (stream_ != nullptr && cudaStreamSynchronize(stream_) != cudaSuccess) {
      std::fprintf(stderr, "cuBQL stream synchronization failed: %s\n", cudaGetErrorString(cudaGetLastError()));
      success = false;
    }
    if (!allocations_.Clear()) {
      std::fprintf(stderr, "cuBQL allocation cleanup failed: %s\n", cudaGetErrorString(cudaGetLastError()));
      success = false;
    }
    if (ownsStream_ && stream_ != nullptr && cudaStreamDestroy(stream_) != cudaSuccess) success = false;
    stream_ = nullptr;
    return success;
  }

 private:
  template <typename T>
  T* Allocate(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::runtime_error("CUDA allocation size overflow");
    T* ptr = nullptr;
    allocations_.malloc(reinterpret_cast<void**>(&ptr), count * sizeof(T), stream_);
    return ptr;
  }

 public:
  void Report() const { timing_.Report(); }

 private:
  cudaStream_t stream_ = nullptr;
  bool ownsStream_;
  Timeline<7> timing_;
  DeviceAllocations allocations_;
};

bool RunOnDevice(int device, const Face* faces, int nFaces, const double* xyz,
                 std::size_t first, std::size_t count, Hit* hits) {
  int previousDevice = 0;
  if (cudaGetDevice(&previousDevice) != cudaSuccess) return false;
  const bool changeDevice = previousDevice != device;
  if (changeDevice && cudaSetDevice(device) != cudaSuccess) return false;

  bool success = false;
  try {
    DeviceSession session(device);
    try {
      success = session.Enqueue(faces, nFaces, xyz, first, count, hits);
    } catch (...) {
      success = false;
    }
    if (!session.Close()) success = false;
    if (success) session.Report();
  } catch (...) {
    success = false;
  }
  if (!success) cudaGetLastError();
  if (changeDevice && cudaSetDevice(previousDevice) != cudaSuccess) success = false;
  return success;
}

bool ValidSize(std::size_t count, std::size_t size) {
  return count <= std::numeric_limits<std::size_t>::max() / size;
}

}  // namespace

// The solver has already packed these faces and validated their types.
bool QueryDevice(const Face* faces, int nFaces, const double* deviceXYZ, std::size_t count,
                 double* deviceDistance, bool merge, void* solverStream) {
  if (count == 0) return true;
  if (!faces || !deviceXYZ || !deviceDistance || !solverStream || nFaces <= 0 ||
      nFaces > std::numeric_limits<int>::max() / 2 || !ValidSize(count, 3 * sizeof(double)) ||
      !ValidSize(nFaces, sizeof(Face)) || !ValidSize(nFaces, sizeof(Box))) return false;
  int device;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  DeviceSession session(device, static_cast<cudaStream_t>(solverStream));
  bool success = false;
  try {
    success = session.Enqueue(faces, nFaces, deviceXYZ, 0, count, nullptr, deviceDistance, merge);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cuBQL device query failed: %s\n", e.what());
  }
  if (!session.Close()) return false;
  if (success) session.Report();
  return success;
}

bool Query(const Face* faces, int nFaces, const double* xyz, std::size_t count, int devices,
           Hit* hits) {
  if (devices < 1 || nFaces < 0) return false;
  if (count == 0) return true;
  if (faces == nullptr || xyz == nullptr || hits == nullptr || nFaces == 0) return false;
  if (nFaces > std::numeric_limits<int>::max() / 2) return false;
  if (!ValidSize(count, 3) || !ValidSize(3 * count, sizeof(double)) ||
      !ValidSize(count, sizeof(Hit)) || !ValidSize(static_cast<std::size_t>(nFaces), sizeof(Face)) ||
      !ValidSize(static_cast<std::size_t>(nFaces), sizeof(Box))) {
    return false;
  }

  // Check the packed face type once, before dispatch to any device.
  for (int i = 0; i < nFaces; ++i) {
    if (faces[i].n != 3 && faces[i].n != 4) return false;
  }

  try {
    int currentDevice = 0;
    if (cudaGetDevice(&currentDevice) != cudaSuccess) return false;

    std::vector<Hit> results(count);
    if (devices == 1) {
      if (!RunOnDevice(currentDevice, faces, nFaces, xyz, 0, count, results.data()))
        return false;
    } else {
      int availableDevices = 0;
      if (cudaGetDeviceCount(&availableDevices) != cudaSuccess || devices > availableDevices) return false;

      const int activeDevices = static_cast<int>(std::min<std::size_t>(count, static_cast<std::size_t>(devices)));
      std::vector<unsigned char> status(static_cast<std::size_t>(activeDevices), 0);
      std::vector<std::thread> workers;
      workers.reserve(static_cast<std::size_t>(activeDevices));

      try {
        for (int device = 0; device < activeDevices; ++device) {
          const std::size_t index = static_cast<std::size_t>(device);
          const std::size_t active = static_cast<std::size_t>(activeDevices);
          const std::size_t first = (count / active) * index + std::min(count % active, index);
          const std::size_t deviceCount = count / active + (index < count % active ? 1 : 0);
          workers.emplace_back([&, device, first, deviceCount]() {
            status[static_cast<std::size_t>(device)] = static_cast<unsigned char>(
                RunOnDevice(device, faces, nFaces, xyz, first, deviceCount, results.data()));
          });
        }
      } catch (...) {
        for (std::thread& worker : workers) worker.join();
        return false;
      }
      for (std::thread& worker : workers) worker.join();
      for (unsigned char deviceStatus : status) {
        if (deviceStatus == 0) return false;
      }
    }

    std::copy(results.begin(), results.end(), hits);
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace su2wall
