/*!
 * \file device_mesh.cu
 * \brief Device-resident RCM permutation and edge construction.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "device_mesh.hpp"
#include "mesh_volume.hpp"
#include <cstring>

#include "../../../Common/include/geometry/CPhysicalGeometry.hpp"
#include "../../../Common/include/geometry/dual_grid/CEdge.hpp"
#include "../../include/solvers/CEulerGPU.hpp"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>

namespace su2gpu {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned blocks(std::uint32_t n) { return n / threads + (n % threads != 0); }

struct AllocationError {};

template <class T>
T* Allocate(DeviceMesh& mesh, std::size_t count, const T* source = nullptr) {
  if (!count) return nullptr;
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw AllocationError{};
  // Register an empty slot before cudaMalloc so vector growth cannot leak a device allocation.
  mesh.allocations.push_back(nullptr);
  T* pointer = nullptr;
  if (cudaMalloc(&pointer, count * sizeof(T)) != cudaSuccess) {
    mesh.allocations.pop_back();
    throw AllocationError{};
  }
  mesh.allocations.back() = pointer;
  if (source && cudaMemcpy(pointer, source, count * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
    throw AllocationError{};
  return pointer;
}

template <class T>
T* Allocate(DeviceMesh& mesh, const std::vector<T>& values) {
  return Allocate(mesh, values.size(), values.data());
}

void Release(DeviceMesh& mesh, void* pointer) {
  if (!pointer) return;
  const auto it = std::find(mesh.allocations.begin(), mesh.allocations.end(), pointer);
  if (it != mesh.allocations.end()) mesh.allocations.erase(it);
  cudaFree(pointer);
}

bool Synchronize() { return cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess; }

template <class T>
bool Download(DeviceMesh& mesh, T* host, const T* device, std::size_t count) {
  return !count || cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
}

template <class T>
bool Scan(DeviceMesh& mesh, T* values, int count) {
  std::size_t bytes = 0;
  const auto stream = static_cast<cudaStream_t>(mesh.stream);
  if (cub::DeviceScan::InclusiveSum(nullptr, bytes, values, values, count, stream) != cudaSuccess) return false;
  auto* temporary = Allocate<unsigned char>(mesh, bytes);
  const bool ok = cub::DeviceScan::InclusiveSum(temporary, bytes, values, values, count, stream) == cudaSuccess;
  Release(mesh, temporary);
  return ok;
}

__global__ void InversePermutation(const std::uint32_t* order, std::uint32_t* inverse, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) inverse[order[i]] = i;
}

__global__ void PermuteCoordinates(const std::uint32_t* order, const double* input, double* output, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto old = order[i];
  for (unsigned d = 0; d < 3; ++d) output[3 * i + d] = input[3 * old + d];
}

__global__ void PermuteConnectivity(const std::uint32_t* inverse, const std::uint32_t* input,
                                    std::uint32_t* output, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) output[i] = inverse[input[i]];
}

__global__ void PermuteRowSizes(const std::uint32_t* order, const std::int32_t* oldCells,
                                const std::uint32_t* oldPoints, std::int32_t* newCells,
                                std::uint32_t* newPoints, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto old = order[i];
  newCells[i + 1] = oldCells[old + 1] - oldCells[old];
  newPoints[i + 1] = oldPoints[old + 1] - oldPoints[old];
}

__global__ void PermuteCellRows(const std::uint32_t* order, const std::int32_t* oldOffsets,
                                const std::int32_t* oldCells, const std::int32_t* newOffsets,
                                std::int32_t* newCells, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto old = order[i];
  const auto count = oldOffsets[old + 1] - oldOffsets[old];
  for (std::int32_t k = 0; k < count; ++k) newCells[newOffsets[i] + k] = oldCells[oldOffsets[old] + k];
}

__global__ void PermuteNeighborRows(const std::uint32_t* order, const std::uint32_t* inverse,
                                    const std::uint32_t* oldOffsets, const std::uint32_t* oldNeighbors,
                                    const std::uint32_t* newOffsets, std::uint32_t* newNeighbors,
                                    std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto old = order[i];
  const auto count = oldOffsets[old + 1] - oldOffsets[old];
  auto* row = newNeighbors + newOffsets[i];
  for (std::uint32_t k = 0; k < count; ++k) row[k] = inverse[oldNeighbors[oldOffsets[old] + k]];
  for (std::uint32_t k = 1; k < count; ++k) {
    const auto value = row[k];
    auto j = k;
    while (j && row[j - 1] > value) {
      row[j] = row[j - 1];
      --j;
    }
    row[j] = value;
  }
}

__global__ void CountEdges(const std::uint32_t* offsets, const std::uint32_t* neighbors,
                           std::uint32_t* edgeOffsets, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  std::uint32_t count = 0;
  for (auto a = offsets[i]; a < offsets[i + 1]; ++a) count += i < neighbors[a];
  edgeOffsets[i + 1] = count;
}

__global__ void MakeEdges(const std::uint32_t* offsets, const std::uint32_t* neighbors,
                          const std::uint32_t* edgeOffsets, std::uint32_t* edgeNodes,
                          std::uint32_t* pointEdges, std::int32_t* incident, Edge* solverEdges,
                          std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  auto edge = edgeOffsets[i];
  for (auto a = offsets[i]; a < offsets[i + 1]; ++a) {
    const auto j = neighbors[a];
    if (i < j) {
      edgeNodes[2 * edge] = i;
      edgeNodes[2 * edge + 1] = j;
      solverEdges[edge].left = i;
      solverEdges[edge].right = j;
      solverEdges[edge].normal[0] = solverEdges[edge].normal[1] = solverEdges[edge].normal[2] = 0.0;
      incident[a] = static_cast<std::int32_t>(edge + 1);
      pointEdges[a] = edge++;
    } else {
      auto current = offsets[j];
      const auto end = offsets[j + 1];
      while (current < end && neighbors[current] < j) ++current;
      const auto forward = current;
      while (current < end && neighbors[current] < i) ++current;
      const auto id = edgeOffsets[j] + current - forward;
      incident[a] = -static_cast<std::int32_t>(id + 1);
      pointEdges[a] = id;
    }
  }
}

__global__ void CopyNormals(const double* normals, Edge* edges, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  for (unsigned d = 0; d < 3; ++d) edges[i].normal[d] = normals[3 * i + d];
}

__device__ bool NegativeTetra(const double* coords, std::uint32_t a, std::uint32_t b,
                              std::uint32_t c, std::uint32_t d) {
  double u[3], v[3], w[3], normal[3];
  for (unsigned k = 0; k < 3; ++k) {
    u[k] = coords[3 * b + k] - coords[3 * a + k];
    v[k] = coords[3 * c + k] - coords[3 * a + k];
    w[k] = coords[3 * d + k] - coords[3 * a + k];
  }
  normal[0] = u[1] * v[2] - u[2] * v[1];
  normal[1] = u[2] * v[0] - u[0] * v[2];
  normal[2] = u[0] * v[1] - u[1] * v[0];
  return normal[0] * w[0] + normal[1] * w[1] + normal[2] * w[2] < 0.0;
}

__global__ void CheckHexahedra(const double* coords, std::uint32_t* connectivity, std::uint32_t n,
                               unsigned char* flips, unsigned char* errors) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  auto* cell = connectivity + 8 * i;
  const bool a = NegativeTetra(coords, cell[0], cell[1], cell[2], cell[5]);
  const bool b = NegativeTetra(coords, cell[0], cell[2], cell[3], cell[7]);
  const bool c = NegativeTetra(coords, cell[4], cell[6], cell[5], cell[1]);
  const bool d = NegativeTetra(coords, cell[4], cell[7], cell[6], cell[3]);
  flips[i] = a && b && c && d;
  errors[i] = !flips[i] && (a || b || c || d);
  if (flips[i]) {
    const auto swap = [](auto& x, auto& y) { const auto t = x; x = y; y = t; };
    swap(cell[1], cell[3]);
    swap(cell[5], cell[7]);
  }
}

__global__ void CheckQuadrilaterals(const double* coords, const std::uint32_t* connectivity,
                                    const std::uint32_t* domains, std::uint32_t* boundary,
                                    std::uint32_t n, unsigned char* flips, unsigned char* errors) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  flips[i] = errors[i] = 0;
  if (domains[i] == 0xffffffffu) return;
  auto* face = boundary + 4 * i;
  const auto* cell = connectivity + 8 * domains[i];
  std::uint32_t inside = 0;
  for (unsigned k = 0; k < 8; ++k) {
    bool onFace = false;
    for (unsigned j = 0; j < 4; ++j) onFace |= cell[k] == face[j];
    if (!onFace) {
      inside = cell[k];
      break;
    }
  }
  const bool a = NegativeTetra(coords, face[0], face[1], face[2], inside);
  const bool b = NegativeTetra(coords, face[1], face[2], face[3], inside);
  const bool c = NegativeTetra(coords, face[2], face[3], face[0], inside);
  const bool d = NegativeTetra(coords, face[3], face[0], face[1], inside);
  const unsigned failed = a + b + c + d;
  flips[i] = failed >= 3;
  errors[i] = failed == 2;
  if (flips[i]) {
    const auto value = face[1];
    face[1] = face[3];
    face[3] = value;
  }
}

// Each thread owns a single (marker, vertex). Accumulate the two subfaces
// separately in the original face order, including at multi-marker corners.
__global__ void BoundaryNormals(const double* coords, const std::uint32_t* boundary, const std::uint32_t* offsets,
                                const std::uint32_t* corners, std::uint32_t n, double epsilonSquared,
                                double* normals) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double normal[3]{};
  for (auto at = offsets[i]; at < offsets[i + 1]; ++at) {
    const auto corner = corners[at];
    const auto* face = boundary + (corner / 4) * 4;
    const auto k = corner % 4;
    const auto point = face[k];
    double center[3]{};
    for (unsigned d = 0; d < 3; ++d)
      for (unsigned j = 0; j < 4; ++j) center[d] += coords[3 * face[j] + d] / 4.0;
    for (unsigned side = 0; side < 2; ++side) {
      const auto other = face[(k + (side ? 3 : 1)) % 4];
      double a[3], b[3];
      for (unsigned d = 0; d < 3; ++d) {
        const auto x = coords[3 * point + d];
        const auto mid = 0.5 * (x + coords[3 * other + d]);
        const auto origin = side ? mid : center[d];
        a[d] = x - origin;
        b[d] = (side ? center[d] : mid) - origin;
      }
      normal[0] += 0.5 * (a[1] * b[2] - a[2] * b[1]);
      normal[1] += 0.5 * (a[2] * b[0] - a[0] * b[2]);
      normal[2] += 0.5 * (a[0] * b[1] - a[1] * b[0]);
    }
  }
  if (normal[0] == 0 && normal[1] == 0 && normal[2] == 0) normal[0] = epsilonSquared;
  for (unsigned d = 0; d < 3; ++d) normals[3 * i + d] = normal[d];
}

__global__ void NormalNeighbors(const double* coords, const std::uint32_t* offsets,
                                const std::uint32_t* neighbors, const std::uint32_t* vertices,
                                const double* normals, std::uint32_t* result, std::uint32_t n) {
  const auto a = blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= n) return;
  const auto i = vertices[a];
  const auto* normal = normals + 3 * a;
  double best = -1.0;
  std::uint32_t selected = 0;
  for (auto k = offsets[i]; k < offsets[i + 1]; ++k) {
    const auto j = neighbors[k];
    double dot = 0, length2 = 0, normal2 = 0;
    for (unsigned d = 0; d < 3; ++d) {
      const auto delta = coords[3 * j + d] - coords[3 * i + d];
      dot += delta * normal[d];
      length2 += delta * delta;
      normal2 += normal[d] * normal[d];
    }
    const auto cosine = dot / (sqrt(length2) * sqrt(normal2));
    if (cosine >= best) {
      best = cosine;
      selected = j;
    }
  }
  result[a] = selected;
}

__global__ void BoundaryQuality(const std::uint32_t* vertices, const double* normals, double* areaMin,
                                double* areaMax, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto area = sqrt(normals[3 * i] * normals[3 * i] + normals[3 * i + 1] * normals[3 * i + 1] +
                         normals[3 * i + 2] * normals[3 * i + 2]);
  const auto bits = __double_as_longlong(area);
  atomicMin(reinterpret_cast<unsigned long long*>(areaMin + vertices[i]), static_cast<unsigned long long>(bits));
  atomicMax(reinterpret_cast<unsigned long long*>(areaMax + vertices[i]), static_cast<unsigned long long>(bits));
}

__global__ void NormalizeQuality(double* orthogonality, const double* surfaceArea, const double* areaMin,
                                 const double* areaMax, const double* subVolumeMin, const double* subVolumeMax,
                                 double* aspect, double* ratio, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  orthogonality[i] /= surfaceArea[i];
  aspect[i] = areaMax[i] / areaMin[i];
  ratio[i] = subVolumeMax[i] / subVolumeMin[i];
}

__global__ void InitializeCurvature(double* curvature, double* sharp, std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    curvature[i] = 0.0;
    sharp[i] = 1.e20;
  }
}

__global__ void MarkerAreas(const std::uint32_t* markers, const double* normals, double* areas,
                            std::uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto area = sqrt(normals[3 * i] * normals[3 * i] + normals[3 * i + 1] * normals[3 * i + 1] +
                         normals[3 * i + 2] * normals[3 * i + 2]);
  atomicAdd(areas + markers[i], area);
}

}  // namespace

DeviceMesh::~DeviceMesh() {
  for (auto it = allocations.rbegin(); it != allocations.rend(); ++it) cudaFree(*it);
  if (stream) cudaStreamDestroy(static_cast<cudaStream_t>(stream));
}

std::shared_ptr<DeviceMesh> CreateDeviceMesh(CPhysicalGeometry& geometry, const CConfig& config) {
  // These backends consume host geometry. Do not allocate a second mesh.
  const auto* schedule = std::getenv("SU2_CUDA_LU_SGS");
  if (std::getenv("SU2_CUDA_AMGX") ||
      (schedule && std::strcmp(schedule, "LINE") == 0 && config.GetKind_Linear_Solver_Prec() == LU_SGS))
    return nullptr;
  if (const char* count = std::getenv("SU2_CUDA_GPUS"); count && std::strtol(count, nullptr, 10) > 1) return nullptr;
  const auto n = geometry.GetnPoint();
  const auto cells = geometry.GetnElem();
  if (!n || n > std::numeric_limits<std::uint32_t>::max() / 3 || n != geometry.GetnPointDomain() || !cells ||
      cells != geometry.GetnElemHexa() || cells > std::numeric_limits<std::uint32_t>::max() / 8 ||
      geometry.GetnDim() != 3) {
    return nullptr;
  }

  try {
    auto mesh = std::make_shared<DeviceMesh>();
    mesh->points = n;
    mesh->elements = cells;
    if (cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&mesh->stream)) != cudaSuccess) return nullptr;

    std::vector<double> coordinates(3 * n);
    std::vector<std::uint32_t> connectivity(8 * cells), pointOffsets(n + 1);
    std::vector<std::int32_t> cellOffsets(n + 1), pointCells(8 * cells);
    for (unsigned long i = 0; i < n; ++i) {
      for (unsigned d = 0; d < 3; ++d) coordinates[3 * i + d] = geometry.nodes->GetCoord(i, d);
      cellOffsets[i + 1] = cellOffsets[i] + geometry.nodes->GetnElem(i);
      pointOffsets[i + 1] = pointOffsets[i] + geometry.nodes->GetnPoint(i);
      for (auto k = 0u; k < geometry.nodes->GetnElem(i); ++k)
        pointCells[cellOffsets[i] + k] = geometry.nodes->GetElem(i, k);
    }
    for (unsigned long i = 0; i < cells; ++i) {
      if (!geometry.elem[i] || geometry.elem[i]->GetVTK_Type() != HEXAHEDRON) return nullptr;
      for (unsigned k = 0; k < 8; ++k) connectivity[8 * i + k] = geometry.elem[i]->GetNode(k);
    }
    std::vector<std::uint32_t> neighbors(pointOffsets[n]);
    mesh->incidences = pointOffsets[n];
    for (unsigned long i = 0; i < n; ++i)
      for (auto k = 0u; k < geometry.nodes->GetnPoint(i); ++k)
        neighbors[pointOffsets[i] + k] = geometry.nodes->GetPoint(i, k);

    std::vector<std::uint32_t> boundaryNodes;
    for (auto m = 0u; m < geometry.GetnMarker(); ++m) {
      const auto kind = config.GetMarker_All_KindBC(m);
      if (kind == INTERNAL_BOUNDARY || kind == SEND_RECEIVE) return nullptr;
      for (auto f = 0ul; f < geometry.nElem_Bound[m]; ++f) {
        const auto* face = geometry.bound[m][f];
        if (!face || face->GetVTK_Type() != QUADRILATERAL || face->GetnNodes() != 4) return nullptr;
        for (unsigned k = 0; k < 4; ++k) boundaryNodes.push_back(face->GetNode(k));
      }
    }
    if (boundaryNodes.empty() || boundaryNodes.size() > std::numeric_limits<std::uint32_t>::max()) return nullptr;
    mesh->boundaryCount = boundaryNodes.size() / 4;

    mesh->coordinates = Allocate(*mesh, coordinates);
    mesh->connectivity = Allocate(*mesh, connectivity);
    mesh->cellOffsets = Allocate(*mesh, cellOffsets);
    mesh->pointCells = Allocate(*mesh, pointCells);
    mesh->pointOffsets = Allocate(*mesh, pointOffsets);
    mesh->pointNeighbors = Allocate(*mesh, neighbors);
    mesh->boundaryNodes = Allocate(*mesh, boundaryNodes);
    return mesh;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return nullptr;
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

bool PermuteDeviceMesh(DeviceMesh& mesh, const std::vector<unsigned long>& order) {
  const auto n = mesh.points;
  if (order.size() != n || !mesh.coordinates || !mesh.pointNeighbors) return false;
  try {
    std::vector<std::uint32_t> hostOrder(n);
    for (unsigned long i = 0; i < n; ++i) {
      if (order[i] >= n) return false;
      hostOrder[i] = order[i];
    }
    auto* deviceOrder = Allocate(mesh, hostOrder);
    auto* inverse = Allocate<std::uint32_t>(mesh, n);
    InversePermutation<<<blocks(n), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(deviceOrder, inverse, n);

    auto* coordinates = Allocate<double>(mesh, 3 * n);
    auto* connectivity = Allocate<std::uint32_t>(mesh, 8 * mesh.elements);
    auto* cellOffsets = Allocate<std::int32_t>(mesh, n + 1);
    auto* pointOffsets = Allocate<std::uint32_t>(mesh, n + 1);
    auto* pointCells = Allocate<std::int32_t>(mesh, 8 * mesh.elements);
    auto* neighbors = Allocate<std::uint32_t>(mesh, mesh.incidences);
    auto* boundaryNodes = Allocate<std::uint32_t>(mesh, 4 * mesh.boundaryCount);
    cudaMemsetAsync(cellOffsets, 0, sizeof(std::int32_t), static_cast<cudaStream_t>(mesh.stream));
    cudaMemsetAsync(pointOffsets, 0, sizeof(std::uint32_t), static_cast<cudaStream_t>(mesh.stream));

    const auto stream = static_cast<cudaStream_t>(mesh.stream);
    PermuteCoordinates<<<blocks(n), threads, 0, stream>>>(deviceOrder, mesh.coordinates, coordinates, n);
    PermuteConnectivity<<<blocks(8 * mesh.elements), threads, 0, stream>>>(inverse, mesh.connectivity, connectivity,
                                                                           8 * mesh.elements);
    if (mesh.boundaryCount)
      PermuteConnectivity<<<blocks(4 * mesh.boundaryCount), threads, 0, stream>>>(inverse, mesh.boundaryNodes,
                                                                                 boundaryNodes, 4 * mesh.boundaryCount);
    PermuteRowSizes<<<blocks(n), threads, 0, stream>>>(deviceOrder, mesh.cellOffsets, mesh.pointOffsets, cellOffsets,
                                                       pointOffsets, n);
    if (!Scan(mesh, cellOffsets, n + 1) || !Scan(mesh, pointOffsets, n + 1)) return false;
    PermuteCellRows<<<blocks(n), threads, 0, stream>>>(deviceOrder, mesh.cellOffsets, mesh.pointCells, cellOffsets,
                                                       pointCells, n);
    PermuteNeighborRows<<<blocks(n), threads, 0, stream>>>(deviceOrder, inverse, mesh.pointOffsets,
                                                           mesh.pointNeighbors, pointOffsets, neighbors, n);
    if (!Synchronize()) return false;
    Release(mesh, mesh.coordinates);
    Release(mesh, mesh.connectivity);
    Release(mesh, mesh.cellOffsets);
    Release(mesh, mesh.pointCells);
    Release(mesh, mesh.pointOffsets);
    Release(mesh, mesh.pointNeighbors);
    Release(mesh, mesh.boundaryNodes);
    Release(mesh, deviceOrder);
    Release(mesh, inverse);
    mesh.coordinates = coordinates;
    mesh.connectivity = connectivity;
    mesh.cellOffsets = cellOffsets;
    mesh.pointCells = pointCells;
    mesh.pointOffsets = pointOffsets;
    mesh.pointNeighbors = neighbors;
    mesh.boundaryNodes = boundaryNodes;
    mesh.permuted = true;
    return true;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  } catch (const std::bad_alloc&) {
    return false;
  }
}

bool CheckDeviceOrientation(CPhysicalGeometry& geometry, const CConfig& config, DeviceMesh& mesh) {
  if (!mesh.permuted) return false;
  try {
    std::vector<std::uint32_t> domains(mesh.boundaryCount);
    for (std::uint32_t f = 0, i = 0; f < geometry.GetnMarker(); ++f) {
      const bool skip = config.GetMarker_All_KindBC(f) == INTERNAL_BOUNDARY;
      for (auto k = 0ul; k < geometry.nElem_Bound[f]; ++k, ++i)
        domains[i] = skip ? std::numeric_limits<std::uint32_t>::max() : geometry.bound[f][k]->GetDomainElement();
    }
    mesh.boundaryDomains = Allocate(mesh, domains);
    auto* volumeFlips = Allocate<unsigned char>(mesh, mesh.elements);
    auto* volumeErrors = Allocate<unsigned char>(mesh, mesh.elements);
    auto* boundaryFlips = Allocate<unsigned char>(mesh, mesh.boundaryCount);
    auto* boundaryErrors = Allocate<unsigned char>(mesh, mesh.boundaryCount);
    CheckHexahedra<<<blocks(mesh.elements), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(
        mesh.coordinates, mesh.connectivity, mesh.elements, volumeFlips, volumeErrors);
    if (mesh.boundaryCount)
      CheckQuadrilaterals<<<blocks(mesh.boundaryCount), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(
          mesh.coordinates, mesh.connectivity, mesh.boundaryDomains, mesh.boundaryNodes, mesh.boundaryCount,
          boundaryFlips, boundaryErrors);
    if (!Synchronize()) return false;

    std::vector<unsigned char> flips(mesh.elements), errors(mesh.elements);
    if (!Download(mesh, flips.data(), volumeFlips, flips.size()) ||
        !Download(mesh, errors.data(), volumeErrors, errors.size())) return false;
    std::vector<unsigned char> faceFlips(mesh.boundaryCount), faceErrors(mesh.boundaryCount);
    if (!Download(mesh, faceFlips.data(), boundaryFlips, faceFlips.size()) ||
        !Download(mesh, faceErrors.data(), boundaryErrors, faceErrors.size())) return false;
    Release(mesh, volumeFlips);
    Release(mesh, volumeErrors);
    Release(mesh, boundaryFlips);
    Release(mesh, boundaryErrors);

    unsigned long volumeFlip = 0, volumeError = 0;
    for (std::uint32_t i = 0; i < mesh.elements; ++i) {
      if (flips[i]) {
        geometry.elem[i]->Change_Orientation();
        ++volumeFlip;
      }
      volumeError += errors[i] != 0;
    }
    unsigned long boundaryFlip = 0, boundaryError = 0;
    for (std::uint32_t f = 0, i = 0; f < geometry.GetnMarker(); ++f) {
      for (auto k = 0ul; k < geometry.nElem_Bound[f]; ++k, ++i) {
        if (faceFlips[i]) {
          geometry.bound[f][k]->Change_Orientation();
          ++boundaryFlip;
        }
        boundaryError += faceErrors[i] != 0;
      }
    }
    if (volumeFlip) std::cout << "There has been a re-orientation of " << volumeFlip << " HEXAHEDRON volume elements.\n";
    if (volumeError)
      std::cout << ">>> WARNING: " << volumeError
                << " HEXAHEDRON volume elements are distorted.\n    It was not possible to determine if their orientation is correct."
                << std::endl;
    if (!volumeFlip && !volumeError) std::cout << "All volume elements are correctly oriented." << std::endl;
    if (boundaryFlip)
      std::cout << "There has been a re-orientation of " << boundaryFlip << " QUADRILATERAL surface elements.\n";
    if (boundaryError)
      std::cout << ">>> WARNING: " << boundaryError
                << " QUADRILATERAL surface elements are distorted.\n    It was not possible to determine if their orientation is correct."
                << std::endl;
    if (!boundaryFlip && !boundaryError) std::cout << "All surface elements are correctly oriented." << std::endl;
    std::cout << "CUDA mesh: resident orientation checks." << std::endl;
    return true;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  } catch (const std::bad_alloc&) {
    return false;
  }
}

bool BuildDeviceEdges(CPhysicalGeometry& geometry, DeviceMesh& mesh) {
  if (!mesh.permuted || mesh.edgesReady) return false;
  const auto n = mesh.points;
  try {
    auto* edgeOffsets = Allocate<std::uint32_t>(mesh, n + 1);
    cudaMemsetAsync(edgeOffsets, 0, sizeof(std::uint32_t), static_cast<cudaStream_t>(mesh.stream));
    CountEdges<<<blocks(n), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(mesh.pointOffsets,
                                                                                  mesh.pointNeighbors, edgeOffsets, n);
    if (!Scan(mesh, edgeOffsets, n + 1)) return false;
    std::uint32_t count = 0;
    if (!Download(mesh, &count, edgeOffsets + n, 1) || !count) return false;
    if (count > std::numeric_limits<std::uint32_t>::max() / 3 || 2 * count != mesh.incidences) return false;
    mesh.edges = count;
    mesh.edgeNodes = Allocate<std::uint32_t>(mesh, 2 * count);
    mesh.pointEdges = Allocate<std::uint32_t>(mesh, mesh.incidences);
    mesh.incident = Allocate<std::int32_t>(mesh, mesh.incidences);
    mesh.solverEdges = Allocate<Edge>(mesh, count);
    MakeEdges<<<blocks(n), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(
        mesh.pointOffsets, mesh.pointNeighbors, edgeOffsets, mesh.edgeNodes, mesh.pointEdges, mesh.incident,
        mesh.solverEdges, n);
    if (!Synchronize()) return false;

    // Host topology is needed for scheduling. Download neighbors only for
    // explicit verification of every RCM row, never on the regular path.
    std::vector<std::uint32_t> edgeNodes(2 * count);
    mesh.hostIncident.resize(mesh.incidences);
    mesh.hostRow.resize(size_t(n) + 1);
    auto& incident = mesh.hostIncident;
    auto& offsets = mesh.hostRow;
    if (!Download(mesh, edgeNodes.data(), mesh.edgeNodes, edgeNodes.size()) ||
        !Download(mesh, incident.data(), mesh.incident, incident.size()) ||
        !Download(mesh, offsets.data(), mesh.pointOffsets, offsets.size()) ||
        offsets.front() != 0 || offsets.back() != mesh.incidences) return false;

    const char* setting = std::getenv("SU2_CUDA_DEVICE_MESH");
    const bool verify = setting && std::strcmp(setting, "VERIFY") == 0;
    std::vector<std::uint32_t> neighbors;
    if (verify) {
      neighbors.resize(mesh.incidences);
      if (!Download(mesh, neighbors.data(), mesh.pointNeighbors, neighbors.size())) return false;
    }
    int invalid = 0;
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (std::uint32_t i = 0; i < n; ++i) {
      const auto end = offsets[i + 1];
      if (end > mesh.incidences || end < offsets[i] || end - offsets[i] != geometry.nodes->GetnPoint(i)) {
        invalid = 1;
        continue;
      }
      for (auto a = offsets[i]; a < end; ++a) {
        const auto signedId = incident[a];
        if (!signedId || signedId < -static_cast<int>(count) || signedId > static_cast<int>(count)) {
          invalid = 1;
          continue;
        }
        if (verify) {
          const auto id = std::abs(signedId) - 1;
          const auto neighbor = geometry.nodes->GetPoint(i, a - offsets[i]);
          invalid |= neighbors[a] != neighbor || edgeNodes[2 * id + (signedId < 0)] != i ||
                     edgeNodes[2 * id + (signedId > 0)] != neighbor;
        }
      }
    }
    if (invalid) return false;
    if (verify) std::cout << "CUDA mesh: verified resident RCM rows and signed edges." << std::endl;

    mesh.hostEdges.resize(count);
    SU2_OMP(parallel for schedule(static))
    for (std::uint32_t e = 0; e < count; ++e) {
      mesh.hostEdges[e].left = edgeNodes[2 * e];
      mesh.hostEdges[e].right = edgeNodes[2 * e + 1];
    }

    geometry.edges = new CEdge(count, 3);
    geometry.SetnEdge(count);
    SU2_OMP(parallel for schedule(static))
    for (std::uint32_t e = 0; e < count; ++e)
      geometry.edges->SetNodes(e, edgeNodes[2 * e], edgeNodes[2 * e + 1]);
    geometry.edges->SetPaddingNodes();
    SU2_OMP(parallel for schedule(static))
    for (std::uint32_t i = 0; i < n; ++i)
      for (auto a = offsets[i]; a < offsets[i + 1]; ++a)
        geometry.nodes->SetEdge(i, std::abs(incident[a]) - 1, a - offsets[i]);
    Release(mesh, edgeOffsets);
    mesh.edgesReady = true;
    std::cout << "CUDA mesh: resident edge topology, " << count << " edges." << std::endl;
    return true;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  } catch (const std::bad_alloc&) {
    return false;
  }
}

bool AllocateVolumeResults(DeviceMesh& mesh) {
  if (!mesh.edgesReady) return false;
  try {
    mesh.elementCenters = Allocate<double>(mesh, 3 * mesh.elements);
    mesh.edgeNormals = Allocate<double>(mesh, 3 * mesh.edges);
    mesh.volumes = Allocate<double>(mesh, mesh.points);
    mesh.orthogonality = Allocate<double>(mesh, mesh.points);
    mesh.surfaceArea = Allocate<double>(mesh, mesh.points);
    mesh.areaMin = Allocate<double>(mesh, mesh.points);
    mesh.areaMax = Allocate<double>(mesh, mesh.points);
    mesh.subVolumeMin = Allocate<double>(mesh, mesh.points);
    mesh.subVolumeMax = Allocate<double>(mesh, mesh.points);
    return true;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  }
}

bool FinalizeDeviceEdges(DeviceMesh& mesh, const double* normals) {
  if (!mesh.edgesReady || !mesh.edgeNormals || !mesh.solverEdges) return false;
  CopyNormals<<<blocks(mesh.edges), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(
      mesh.edgeNormals, mesh.solverEdges, mesh.edges);
  if (!Synchronize()) return false;
  SU2_OMP(parallel for schedule(static))
  for (std::uint32_t e = 0; e < mesh.edges; ++e)
    for (unsigned d = 0; d < 3; ++d) mesh.hostEdges[e].normal[d] = normals[3 * e + d];
  mesh.volumesReady = true;
  return true;
}

bool ComputeDeviceBoundaries(CPhysicalGeometry& geometry, const CConfig& config, DeviceMesh& mesh,
                             const VolumeResultView& results) {
  if (!mesh.volumesReady) return false;
  try {
    // One slot per (marker, boundary vertex). A corner can have multiple
    // independent normals, without a dense marker-by-volume-point matrix.
    const auto stream = static_cast<cudaStream_t>(mesh.stream);
    const auto markerCount = geometry.GetnMarker();
    const auto globalCount = config.GetnMarker_CfgFile();
    std::vector<std::uint32_t> vertices, areaMarkers, faceVertices;
    faceVertices.reserve(size_t(mesh.boundaryCount) * 4);
    for (auto m = 0u; m < markerCount; ++m) {
      unsigned global = 0;
      while (global < globalCount && config.GetMarker_All_TagBound(m) != config.GetMarker_CfgFile_TagBound(global))
        ++global;
      if (global == globalCount) return false;
      const auto start = vertices.size();
      if (geometry.nVertex[m] > std::numeric_limits<std::uint32_t>::max() / 3 - start) return false;
      for (auto v = 0ul; v < geometry.nVertex[m]; ++v) {
        vertices.push_back(geometry.vertex[m][v]->GetNode());
        areaMarkers.push_back(global);
      }
      for (auto f = 0ul; f < geometry.nElem_Bound[m]; ++f)
        for (unsigned k = 0; k < 4; ++k) {
          const auto point = geometry.bound[m][f]->GetNode(k);
          const auto v = geometry.nodes->GetVertex(point, m);
          if (v < 0 || static_cast<unsigned long>(v) >= geometry.nVertex[m]) return false;
          faceVertices.push_back(static_cast<std::uint32_t>(start + v));
        }
    }
    if (vertices.empty() || faceVertices.size() != size_t(mesh.boundaryCount) * 4) return false;
    const char* setting = std::getenv("SU2_CUDA_DEVICE_MESH");
    if (setting && std::strcmp(setting, "VERIFY") == 0) {
      std::vector<std::uint32_t> boundary(faceVertices.size());
      if (!Download(mesh, boundary.data(), mesh.boundaryNodes, boundary.size())) return false;
      for (size_t i = 0; i < boundary.size(); ++i)
        if (vertices[faceVertices[i]] != boundary[i]) return false;
    }
    mesh.vertexCount = vertices.size();
    const size_t components = 3 * vertices.size();
    mesh.vertexNodes = Allocate(mesh, vertices);
    mesh.vertexNormals = Allocate<double>(mesh, components);
    mesh.normalNeighbors = Allocate<std::uint32_t>(mesh, vertices.size());
    std::vector<std::uint32_t> offsets(vertices.size() + 1, 0), corners(faceVertices.size());
    for (auto slot : faceVertices) ++offsets[slot + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    for (size_t i = 0; i < faceVertices.size(); ++i) corners[cursor[faceVertices[i]]++] = i;
    auto* rows = Allocate(mesh, offsets);
    auto* entries = Allocate(mesh, corners);
    auto* areaMarkerIds = Allocate(mesh, areaMarkers);
    auto* areas = Allocate<double>(mesh, globalCount);
    if (cudaMemsetAsync(areas, 0, size_t(globalCount) * sizeof(double), stream) != cudaSuccess) return false;

    BoundaryNormals<<<blocks(mesh.vertexCount), threads, 0, stream>>>(
        mesh.coordinates, mesh.boundaryNodes, rows, entries, mesh.vertexCount, EPS * EPS, mesh.vertexNormals);
    BoundaryQuality<<<blocks(mesh.vertexCount), threads, 0, stream>>>(
        mesh.vertexNodes, mesh.vertexNormals, mesh.areaMin, mesh.areaMax, mesh.vertexCount);
    NormalizeQuality<<<blocks(mesh.points), threads, 0, stream>>>(
        mesh.orthogonality, mesh.surfaceArea, mesh.areaMin, mesh.areaMax, mesh.subVolumeMin, mesh.subVolumeMax,
        mesh.areaMax, mesh.subVolumeMax, mesh.points);
    NormalNeighbors<<<blocks(mesh.vertexCount), threads, 0, stream>>>(
        mesh.coordinates, mesh.pointOffsets, mesh.pointNeighbors, mesh.vertexNodes, mesh.vertexNormals,
        mesh.normalNeighbors, mesh.vertexCount);
    MarkerAreas<<<blocks(mesh.vertexCount), threads, 0, stream>>>(areaMarkerIds, mesh.vertexNormals, areas,
                                                                 mesh.vertexCount);
    if (!Synchronize()) return false;

    std::vector<double> normals(components), surfaceAreas(globalCount);
    std::vector<std::uint32_t> neighbors(vertices.size());
    if (!Download(mesh, normals.data(), mesh.vertexNormals, components) ||
        !Download(mesh, neighbors.data(), mesh.normalNeighbors, neighbors.size()) ||
        !Download(mesh, surfaceAreas.data(), areas, surfaceAreas.size()) ||
        !Download(mesh, results.orthogonality, mesh.orthogonality, mesh.points) ||
        !Download(mesh, results.areaMax, mesh.areaMax, mesh.points) ||
        !Download(mesh, results.subVolumeMax, mesh.subVolumeMax, mesh.points)) return false;
    Release(mesh, rows);
    Release(mesh, entries);
    Release(mesh, areas);
    Release(mesh, areaMarkerIds);
    // Do not change host normals until the last possible fallback. ALLOCATE
    // on the CPU accumulates onto the original zero-initialized vertices.
    geometry.SurfaceAreaCfgFile.swap(surfaceAreas);
    for (auto m = 0u, a = 0u; m < markerCount; ++m) {
      const auto kind = config.GetMarker_All_KindBC(m);
      for (auto v = 0ul; v < geometry.nVertex[m]; ++v, ++a) {
        geometry.vertex[m][v]->SetNormal(normals.data() + 3 * a);
        if (kind != NEARFIELD_BOUNDARY) geometry.vertex[m][v]->SetNormal_Neighbor(neighbors[a]);
      }
    }
    geometry.ComputeModifiedSymmetryNormals(&config);
    std::cout << "CUDA mesh: resident boundary normals, normal neighbors and marker areas. " << mesh.vertexCount
              << " sparse normal slots." << std::endl;
    return true;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  } catch (const std::bad_alloc&) {
    return false;
  }
}

void ReleaseDeviceMeshWorkspace(DeviceMesh& mesh) {
  const auto release = [&](auto*& pointer) {
    Release(mesh, pointer);
    pointer = nullptr;
  };
  release(mesh.connectivity);
  release(mesh.cellOffsets);
  release(mesh.pointCells);
  release(mesh.pointNeighbors);
  release(mesh.boundaryNodes);
  release(mesh.boundaryDomains);
  release(mesh.vertexNodes);
  release(mesh.normalNeighbors);
  release(mesh.vertexNormals);
  release(mesh.edgeNodes);
  release(mesh.pointEdges);
  release(mesh.elementCenters);
  release(mesh.edgeNormals);
  release(mesh.orthogonality);
  release(mesh.surfaceArea);
  release(mesh.areaMin);
  release(mesh.areaMax);
  release(mesh.subVolumeMin);
  release(mesh.subVolumeMax);
  release(mesh.curvature);
  release(mesh.sharpDistance);
}

bool ComputeDeviceCurvature(CPhysicalGeometry& geometry, DeviceMesh& mesh) {
  if (!mesh.volumesReady) return false;
  try {
    mesh.curvature = Allocate<double>(mesh, mesh.points);
    mesh.sharpDistance = Allocate<double>(mesh, mesh.points);
    InitializeCurvature<<<blocks(mesh.points), threads, 0, static_cast<cudaStream_t>(mesh.stream)>>>(
        mesh.curvature, mesh.sharpDistance, mesh.points);
    if (!Synchronize()) return false;
    std::vector<double> zeros(mesh.points, 0.0), sharp(mesh.points, 1.e20);
    if (!Download(mesh, zeros.data(), mesh.curvature, zeros.size()) ||
        !Download(mesh, sharp.data(), mesh.sharpDistance, sharp.size())) return false;
    for (std::uint32_t i = 0; i < mesh.points; ++i) {
      geometry.nodes->SetCurvature(i, zeros[i]);
      geometry.nodes->SetSharpEdge_Distance(i, sharp[i]);
    }
    std::cout << "Max K: 0. Mean K: 0. Standard deviation K: 0.\n"
              << "CUDA mesh: no triangular surface, initialized curvature and sharp-edge distances." << std::endl;
    return true;
  } catch (const AllocationError&) {
    cudaGetLastError();
    return false;
  } catch (const std::bad_alloc&) {
    return false;
  }
}

}  // namespace su2gpu
