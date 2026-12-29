/*!
 * \file mesh_volume.cu
 * \brief CUDA kernels for 3D hexahedral dual control volumes and quality metrics.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "mesh_volume.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace su2gpu {
namespace detail {
namespace {

constexpr unsigned kThreads = 128;
__device__ const std::uint8_t kFaces[6][4] = {{0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6},
                                              {3, 0, 4, 7}, {0, 3, 2, 1}, {4, 5, 6, 7}};

__device__ inline bool finite(double value) { return isfinite(value); }

__device__ inline void loadCoordinates(const double* coordinates, const std::uint32_t* connectivity,
                                       std::uint32_t iElem, double x[8][3]) {
#pragma unroll
  for (unsigned node = 0; node < 8; ++node) {
    const std::uint32_t point = connectivity[iElem * 8 + node];
#pragma unroll
    for (unsigned dim = 0; dim < 3; ++dim) x[node][dim] = coordinates[point * 3 + dim];
  }
}

__device__ inline void faceCenter(const double x[8][3], unsigned face, double center[3]) {
#pragma unroll
  for (unsigned dim = 0; dim < 3; ++dim) {
    center[dim] = 0.0;
#pragma unroll
    for (unsigned node = 0; node < 4; ++node) center[dim] += x[kFaces[face][node]][dim] / 4.0;
  }
}

__device__ inline void edgeCenter(const double x[8][3], unsigned first, unsigned second, double center[3]) {
#pragma unroll
  for (unsigned dim = 0; dim < 3; ++dim) center[dim] = 0.5 * (x[first][dim] + x[second][dim]);
}

__device__ inline void crossProduct(const double* a, const double* b, double* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ inline double subVolume(const double x[8][3], unsigned point, const double edge[3],
                                   const double face[3], const double element[3]) {
  double a[3], b[3], c[3], cross[3];
#pragma unroll
  for (unsigned dim = 0; dim < 3; ++dim) {
    // Match CEdge::GetVolume(point, edge, face, element), including
    // its subtraction origin on high-aspect-ratio cells.
    a[dim] = x[point][dim] - element[dim];
    b[dim] = edge[dim] - element[dim];
    c[dim] = face[dim] - element[dim];
  }
  crossProduct(a, b, cross);
  return fabs(c[0] * cross[0] + c[1] * cross[1] + c[2] * cross[2]) / 6.0;
}

__global__ void computeElements(VolumeMeshView mesh, double* centers, std::uint32_t* invalid) {
  const std::uint32_t iElem = blockIdx.x * blockDim.x + threadIdx.x;
  if (iElem >= mesh.nElem) return;

  double x[8][3], center[3] = {0.0, 0.0, 0.0};
  loadCoordinates(mesh.coordinates, mesh.connectivity, iElem, x);
#pragma unroll
  for (unsigned dim = 0; dim < 3; ++dim) {
#pragma unroll
    for (unsigned node = 0; node < 8; ++node) center[dim] += x[node][dim] / 8.0;
    centers[iElem * 3 + dim] = center[dim];
  }

  if (!finite(center[0]) || !finite(center[1]) || !finite(center[2])) atomicOr(invalid, 1u);
}

__global__ void computeEdges(VolumeMeshView mesh, const double* centers, double* normals, std::uint32_t* invalid) {
  const std::uint32_t iEdge = blockIdx.x * blockDim.x + threadIdx.x;
  if (iEdge >= mesh.nEdge) return;

  const std::uint32_t firstPoint = mesh.edgeNodes[iEdge * 2];
  const std::uint32_t secondPoint = mesh.edgeNodes[iEdge * 2 + 1];
  double normal[3] = {0.0, 0.0, 0.0};

  for (std::uint32_t at = mesh.elementOffsets[firstPoint]; at < mesh.elementOffsets[firstPoint + 1]; ++at) {
    const std::uint32_t iElem = mesh.pointElements[at];
    double x[8][3];
    loadCoordinates(mesh.coordinates, mesh.connectivity, iElem, x);

    unsigned localFirst = 8, localSecond = 8;
#pragma unroll
    for (unsigned node = 0; node < 8; ++node) {
      if (mesh.connectivity[iElem * 8 + node] == firstPoint) localFirst = node;
      if (mesh.connectivity[iElem * 8 + node] == secondPoint) localSecond = node;
    }
    if (localFirst == 8 || localSecond == 8) continue;

    const double* center = centers + iElem * 3;
#pragma unroll
    for (unsigned face = 0; face < 6; ++face) {
      double fc[3];
      bool computed = false;
#pragma unroll
      for (unsigned edge = 0; edge < 4; ++edge) {
        const unsigned first = kFaces[face][edge];
        const unsigned second = kFaces[face][(edge + 1) % 4];
        if (!((first == localFirst && second == localSecond) || (first == localSecond && second == localFirst)))
          continue;
        if (!computed) {
          faceCenter(x, face, fc);
          computed = true;
        }
        double ec[3], a[3], b[3], contribution[3];
        edgeCenter(x, first, second, ec);
        if (mesh.connectivity[iElem * 8 + first] > mesh.connectivity[iElem * 8 + second]) {
#pragma unroll
          for (unsigned dim = 0; dim < 3; ++dim) {
            a[dim] = center[dim] - fc[dim];
            b[dim] = ec[dim] - fc[dim];
          }
        } else {
#pragma unroll
          for (unsigned dim = 0; dim < 3; ++dim) {
            a[dim] = center[dim] - ec[dim];
            b[dim] = fc[dim] - ec[dim];
          }
        }
        crossProduct(a, b, contribution);
#pragma unroll
        for (unsigned dim = 0; dim < 3; ++dim) normal[dim] += 0.5 * contribution[dim];
      }
    }
  }

  const double area2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
  if (area2 == 0.0) {
    normal[0] = mesh.epsilonSquared;
    normal[1] = normal[2] = 0.0;
  }
#pragma unroll
  for (unsigned dim = 0; dim < 3; ++dim) {
    normals[iEdge * 3 + dim] = normal[dim];
    if (!finite(normal[dim])) atomicOr(invalid, 1u);
  }
}

__global__ void computePoints(VolumeMeshView mesh, const double* centers, const double* normals,
                              VolumeResultView result, std::uint32_t* invalid) {
  const std::uint32_t iPoint = blockIdx.x * blockDim.x + threadIdx.x;
  if (iPoint >= mesh.nPoint) return;

  double volume = 0.0;
  double orthogonality = 0.0, surfaceArea = 0.0;
  double areaMin = 1.e6, areaMax = 0.0, subVolumeMin = 1.e6, subVolumeMax = 0.0;

  for (std::uint32_t at = mesh.elementOffsets[iPoint]; at < mesh.elementOffsets[iPoint + 1]; ++at) {
    const std::uint32_t iElem = mesh.pointElements[at];
    double x[8][3];
    loadCoordinates(mesh.coordinates, mesh.connectivity, iElem, x);
    unsigned localPoint = 8;
#pragma unroll
    for (unsigned node = 0; node < 8; ++node) {
      if (mesh.connectivity[iElem * 8 + node] == iPoint) localPoint = node;
    }
    if (localPoint == 8) {
      atomicOr(invalid, 1u);
      return;
    }
    const double* center = centers + iElem * 3;

#pragma unroll
    for (unsigned face = 0; face < 6; ++face) {
      unsigned position = 4;
#pragma unroll
      for (unsigned node = 0; node < 4; ++node) {
        if (kFaces[face][node] == localPoint) position = node;
      }
      if (position == 4) continue;
      double fc[3];
      faceCenter(x, face, fc);

#pragma unroll
      for (unsigned item = 0; item < 2; ++item) {
        const unsigned edge = position == 0 ? (item == 0 ? 0 : 3) : position - 1 + item;
        const unsigned first = kFaces[face][edge];
        const unsigned second = kFaces[face][(edge + 1) % 4];
        double ec[3];
        edgeCenter(x, first, second, ec);
        const double contribution = subVolume(x, localPoint, ec, fc, center);
        volume += contribution;
        subVolumeMin = fmin(subVolumeMin, contribution);
        subVolumeMax = fmax(subVolumeMax, contribution);
      }
    }
  }

  for (std::uint32_t at = mesh.edgeOffsets[iPoint]; at < mesh.edgeOffsets[iPoint + 1]; ++at) {
    const std::uint32_t iEdge = mesh.pointEdges[at];
    const std::uint32_t left = mesh.edgeNodes[iEdge * 2];
    const std::uint32_t right = mesh.edgeNodes[iEdge * 2 + 1];
    const double* normal = normals + iEdge * 3;
    double edge[3];
    double distance2 = 0.0, area2 = 0.0;
#pragma unroll
    for (unsigned dim = 0; dim < 3; ++dim) {
      edge[dim] = mesh.coordinates[right * 3 + dim] - mesh.coordinates[left * 3 + dim];
      distance2 += edge[dim] * edge[dim];
      area2 += normal[dim] * normal[dim];
    }
    const double distance = sqrt(distance2);
    const double area = sqrt(area2);
    if (!(distance > 0.0) || !(area > 0.0)) {
      atomicOr(invalid, 1u);
      continue;
    }
    areaMin = fmin(areaMin, area);
    areaMax = fmax(areaMax, area);
    double dot = normal[0] * edge[0] + normal[1] * edge[1] + normal[2] * edge[2];
    dot = fmin(fmax(-1.0, dot / (area * distance)), 1.0);
    orthogonality += area * (90.0 - acos(dot) * 180.0 / mesh.pi);
    surfaceArea += area;
  }

  result.volumes[iPoint] = volume;
  result.orthogonality[iPoint] = orthogonality;
  result.surfaceArea[iPoint] = surfaceArea;
  result.areaMin[iPoint] = areaMin;
  result.areaMax[iPoint] = areaMax;
  result.subVolumeMin[iPoint] = subVolumeMin;
  result.subVolumeMax[iPoint] = subVolumeMax;

  if (!finite(volume) || volume <= 0.0 || !finite(orthogonality) || !finite(surfaceArea) || surfaceArea <= 0.0 ||
      !finite(areaMin) || areaMin <= 0.0 || !finite(areaMax) || !finite(subVolumeMin) || subVolumeMin <= 0.0 ||
      !finite(subVolumeMax))
    atomicOr(invalid, 1u);
}

struct DeviceAllocations {
  std::vector<void*> pointers;

  DeviceAllocations() { pointers.reserve(32); }

  ~DeviceAllocations() {
    for (auto it = pointers.rbegin(); it != pointers.rend(); ++it) cudaFree(*it);
  }

  template <class T>
  T* allocate(std::size_t count) {
    T* pointer = nullptr;
    pointers.push_back(nullptr);
    if (cudaMalloc(&pointer, count * sizeof(T)) != cudaSuccess) {
      cudaGetLastError();
      throw std::bad_alloc();
    }
    pointers.back() = pointer;
    return pointer;
  }
};

template <class T>
bool upload(T* device, const T* host, std::size_t count) {
  return count == 0 || cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

template <class T>
bool download(T* host, const T* device, std::size_t count) {
  return count == 0 || cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
}

inline unsigned blocks(std::uint32_t count) { return (count + kThreads - 1) / kThreads; }

}  // namespace

bool LaunchVolumeKernels(const VolumeMeshView& mesh, const VolumeResultView& result) {
  try {
    DeviceAllocations allocations;
    auto* coordinates = allocations.allocate<double>(std::size_t(mesh.nPoint) * 3);
    auto* connectivity = allocations.allocate<std::uint32_t>(std::size_t(mesh.nElem) * 8);
    auto* edgeNodes = allocations.allocate<std::uint32_t>(std::size_t(mesh.nEdge) * 2);
    auto* elementOffsets = allocations.allocate<std::uint32_t>(std::size_t(mesh.nPoint) + 1);
    auto* pointElements = allocations.allocate<std::uint32_t>(std::size_t(mesh.nElem) * 8);
    auto* edgeOffsets = allocations.allocate<std::uint32_t>(std::size_t(mesh.nPoint) + 1);
    const std::size_t pointEdgeCount = mesh.edgeOffsets[mesh.nPoint];
    auto* pointEdges = allocations.allocate<std::uint32_t>(pointEdgeCount);
    auto* centers = allocations.allocate<double>(std::size_t(mesh.nElem) * 3);
    auto* normals = allocations.allocate<double>(std::size_t(mesh.nEdge) * 3);
    // Keep device allocation and download paired for every point field.
    constexpr double* VolumeResultView::*fields[] = {
        &VolumeResultView::volumes, &VolumeResultView::orthogonality, &VolumeResultView::surfaceArea,
        &VolumeResultView::areaMin, &VolumeResultView::areaMax, &VolumeResultView::subVolumeMin,
        &VolumeResultView::subVolumeMax};
    VolumeResultView deviceResult{};
    for (auto field : fields) deviceResult.*field = allocations.allocate<double>(mesh.nPoint);

    if (!upload(coordinates, mesh.coordinates, std::size_t(mesh.nPoint) * 3) ||
        !upload(connectivity, mesh.connectivity, std::size_t(mesh.nElem) * 8) ||
        !upload(edgeNodes, mesh.edgeNodes, std::size_t(mesh.nEdge) * 2) ||
        !upload(elementOffsets, mesh.elementOffsets, std::size_t(mesh.nPoint) + 1) ||
        !upload(pointElements, mesh.pointElements, std::size_t(mesh.nElem) * 8) ||
        !upload(edgeOffsets, mesh.edgeOffsets, std::size_t(mesh.nPoint) + 1) ||
        !upload(pointEdges, pointEdgeCount ? mesh.pointEdges : nullptr, pointEdgeCount))
      return false;

    VolumeMeshView deviceMesh = mesh;
    deviceMesh.coordinates = coordinates;
    deviceMesh.connectivity = connectivity;
    deviceMesh.edgeNodes = edgeNodes;
    deviceMesh.elementOffsets = elementOffsets;
    deviceMesh.pointElements = pointElements;
    deviceMesh.edgeOffsets = edgeOffsets;
    deviceMesh.pointEdges = pointEdges;
    deviceResult.elementCenters = centers;
    deviceResult.edgeNormals = normals;

    if (!LaunchVolumeKernelsResident(deviceMesh, deviceResult)) return false;
    for (auto field : fields)
      if (!download(result.*field, deviceResult.*field, mesh.nPoint)) return false;
    return download(result.elementCenters, centers, std::size_t(mesh.nElem) * 3) &&
           download(result.edgeNormals, normals, std::size_t(mesh.nEdge) * 3);
  } catch (const std::bad_alloc&) {
    return false;
  }
}

bool LaunchVolumeKernelsResident(const VolumeMeshView& mesh, const VolumeResultView& result) {
  std::uint32_t* invalid = nullptr;
  if (cudaMalloc(&invalid, sizeof(*invalid)) != cudaSuccess || cudaMemset(invalid, 0, sizeof(*invalid)) != cudaSuccess) {
    cudaFree(invalid);
    return false;
  }
  computeElements<<<blocks(mesh.nElem), kThreads>>>(mesh, result.elementCenters, invalid);
  if (cudaGetLastError() != cudaSuccess) {
    cudaFree(invalid);
    return false;
  }
  computeEdges<<<blocks(mesh.nEdge), kThreads>>>(mesh, result.elementCenters, result.edgeNormals, invalid);
  if (cudaGetLastError() != cudaSuccess) {
    cudaFree(invalid);
    return false;
  }
  computePoints<<<blocks(mesh.nPoint), kThreads>>>(mesh, result.elementCenters, result.edgeNormals, result, invalid);
  std::uint32_t hostInvalid = 1;
  const bool ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess &&
                  cudaMemcpy(&hostInvalid, invalid, sizeof(hostInvalid), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  hostInvalid == 0;
  cudaFree(invalid);
  return ok;
}

}  // namespace detail
}  // namespace su2gpu
