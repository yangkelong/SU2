/*!
 * \file mesh_volume.cpp
 * \brief Host orchestration for CUDA dual control-volume construction.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "mesh_volume.hpp"
#include "device_mesh.hpp"

#include "../../../Common/include/geometry/CPhysicalGeometry.hpp"

#include <algorithm>
#include <memory>
#include <new>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>
#include <cuda_runtime.h>

namespace su2gpu {
namespace {

// Outputs are overwritten in full by successful device downloads. Fault in
// large buffers in parallel before the synchronous copies, without serially
// filling every entry. The stride is a performance hint, not a page-size requirement.
std::unique_ptr<double[]> downloadBuffer(std::size_t count) {
  std::unique_ptr<double[]> buffer(new double[count]);
  constexpr std::size_t stride = 4096 / sizeof(double);
  SU2_OMP(parallel for schedule(static) if(count >= 65536))
  for (std::size_t i = 0; i < count; i += stride) buffer[i] = 0.0;
  return buffer;
}

struct HostVolumeData {
  std::unique_ptr<double[]> elementCenters, edgeNormals, volumes;
  std::unique_ptr<double[]> surfaceArea, areaMin, subVolumeMin;
  std::vector<double> orthogonality, aspect, ratio;
  double domainVolume = 0.0;

  void allocate(size_t cells, size_t edges, size_t points, bool resident) {
    elementCenters = downloadBuffer(cells * 3);
    edgeNormals = downloadBuffer(edges * 3);
    volumes = downloadBuffer(points);
    orthogonality.resize(points);
    aspect.resize(points);
    ratio.resize(points);
    if (!resident) {
      surfaceArea = downloadBuffer(points);
      areaMin = downloadBuffer(points);
      subVolumeMin = downloadBuffer(points);
    }
  }

  VolumeResultView view() {
    return {elementCenters.get(), edgeNormals.get(), volumes.get(), orthogonality.data(), surfaceArea.get(),
            areaMin.get(), aspect.data(), subVolumeMin.get(), ratio.data()};
  }

  bool sumVolumes(size_t points) {
    long double total = 0;
    for (size_t i = 0; i < points; ++i) total += volumes[i];
    domainVolume = static_cast<double>(total);
    return std::isfinite(domainVolume) && domainVolume > 0.0;
  }
};

bool prepareAndLaunch(CPhysicalGeometry& geometry, HostVolumeData& data) {
  const auto nPoint = geometry.GetnPoint();
  const auto nElem = geometry.GetnElem();
  const auto nEdge = geometry.GetnEdge();
  constexpr auto indexLimit = std::numeric_limits<std::uint32_t>::max();
  if (geometry.GetnDim() != 3 || !nPoint || !geometry.GetnPointDomain() || !nElem || !nEdge ||
      nElem != geometry.GetnElemHexa() || nPoint > indexLimit / 3 || nElem > indexLimit / 8 || nEdge > indexLimit / 3)
    return false;

  try {
    // Input arrays are temporary. Every entry is filled below before upload.
    using Indices = std::unique_ptr<std::uint32_t[]>;
    std::unique_ptr<double[]> coordinates(new double[nPoint * 3]);
    Indices connectivity(new std::uint32_t[nElem * 8]);
    Indices edgeNodes(new std::uint32_t[nEdge * 2]);
    Indices elementOffsets(new std::uint32_t[nPoint + 1]);
    Indices edgeOffsets(new std::uint32_t[nPoint + 1]);
    elementOffsets[0] = edgeOffsets[0] = 0;
    // Prefix sums give each thread disjoint point-to-cell and point-to-edge rows.
    std::size_t elements = 0, edges = 0;
    for (unsigned long i = 0; i < nPoint; ++i) {
      elements += geometry.nodes->GetnElem(i);
      edges += geometry.nodes->GetnPoint(i);
      if (elements > nElem * 8 || edges > nEdge * 2) return false;
      elementOffsets[i + 1] = elements;
      edgeOffsets[i + 1] = edges;
    }
    if (elements != nElem * 8 || edges != nEdge * 2) return false;
    Indices pointElements(new std::uint32_t[elements]);
    Indices pointEdges(new std::uint32_t[edges]);

    int invalid = 0;
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (unsigned long i = 0; i < nPoint; ++i) {
      for (unsigned dim = 0; dim < 3; ++dim) coordinates[i * 3 + dim] = geometry.nodes->GetCoord(i, dim);
      if (!geometry.nodes->GetDomain(i)) invalid = 1;
      for (auto at = elementOffsets[i]; at < elementOffsets[i + 1]; ++at) {
        const auto cell = geometry.nodes->GetElem(i, at - elementOffsets[i]);
        if (cell >= nElem) invalid = 1;
        pointElements[at] = cell;
      }
      for (auto at = edgeOffsets[i]; at < edgeOffsets[i + 1]; ++at) {
        const long edge = geometry.nodes->GetEdge(i, at - edgeOffsets[i]);
        if (edge < 0 || static_cast<unsigned long>(edge) >= nEdge) invalid = 1;
        pointEdges[at] = edge;
      }
      // Reproduce the serial order of the edge and cell loops.
      std::sort(pointEdges.get() + edgeOffsets[i], pointEdges.get() + edgeOffsets[i + 1]);
      std::sort(pointElements.get() + elementOffsets[i],
                pointElements.get() + elementOffsets[i + 1]);
    }
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (unsigned long i = 0; i < nElem; ++i) {
      const auto* cell = geometry.elem[i];
      if (!cell || cell->GetVTK_Type() != HEXAHEDRON) {
        invalid = 1;
        continue;
      }
      for (unsigned node = 0; node < 8; ++node) {
        const auto point = cell->GetNode(node);
        if (point >= nPoint) invalid = 1;
        for (unsigned j = 0; j < node; ++j)
          if (connectivity[i * 8 + j] == point) invalid = 1;
        connectivity[i * 8 + node] = point;
      }
    }
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (unsigned long i = 0; i < nEdge; ++i) {
      for (unsigned node = 0; node < 2; ++node) {
        const auto point = geometry.edges->GetNode(i, node);
        if (point >= nPoint) invalid = 1;
        edgeNodes[i * 2 + node] = point;
      }
    }
    if (invalid) return false;

    data.allocate(nElem, nEdge, nPoint, false);
    VolumeMeshView mesh{};
    mesh.coordinates = coordinates.get();
    mesh.connectivity = connectivity.get();
    mesh.edgeNodes = edgeNodes.get();
    mesh.elementOffsets = elementOffsets.get();
    mesh.pointElements = pointElements.get();
    mesh.edgeOffsets = edgeOffsets.get();
    mesh.pointEdges = pointEdges.get();
    mesh.nPoint = static_cast<std::uint32_t>(nPoint);
    mesh.nElem = static_cast<std::uint32_t>(nElem);
    mesh.nEdge = static_cast<std::uint32_t>(nEdge);
    mesh.epsilonSquared = EPS * EPS;
    mesh.pi = PI_NUMBER;

    return detail::LaunchVolumeKernels(mesh, data.view()) && data.sumVolumes(nPoint);
  } catch (const std::bad_alloc&) {
    return false;
  }
}

bool prepareResidentLaunch(CPhysicalGeometry& geometry, HostVolumeData& data) {
  auto& resident = *geometry.deviceMesh;
  if (!resident.edgesReady || !AllocateVolumeResults(resident)) return false;
  try {
    data.allocate(resident.elements, resident.edges, resident.points, true);
  } catch (const std::bad_alloc&) {
    return false;
  }

  VolumeMeshView mesh{};
  mesh.coordinates = resident.coordinates;
  mesh.connectivity = resident.connectivity;
  mesh.edgeNodes = resident.edgeNodes;
  mesh.elementOffsets = reinterpret_cast<const std::uint32_t*>(resident.cellOffsets);
  mesh.pointElements = reinterpret_cast<const std::uint32_t*>(resident.pointCells);
  mesh.edgeOffsets = resident.pointOffsets;
  mesh.pointEdges = resident.pointEdges;
  mesh.nPoint = resident.points;
  mesh.nElem = resident.elements;
  mesh.nEdge = resident.edges;
  mesh.epsilonSquared = EPS * EPS;
  mesh.pi = PI_NUMBER;

  VolumeResultView deviceResult{resident.elementCenters, resident.edgeNormals, resident.volumes,
                                resident.orthogonality, resident.surfaceArea, resident.areaMin,
                                resident.areaMax, resident.subVolumeMin, resident.subVolumeMax};
  if (!detail::LaunchVolumeKernelsResident(mesh, deviceResult)) return false;

  // Only the final normalized metrics are needed on the host. Their download
  // is deferred until boundary areas have been added on the device.
  if (cudaMemcpy(data.volumes.get(), resident.volumes, size_t(resident.points) * sizeof(double),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(data.elementCenters.get(), resident.elementCenters, size_t(resident.elements) * 3 * sizeof(double),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(data.edgeNormals.get(), resident.edgeNormals, size_t(resident.edges) * 3 * sizeof(double),
                 cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  return data.sumVolumes(resident.points) && FinalizeDeviceEdges(resident, data.edgeNormals.get());
}

}  // namespace

bool ComputeVolumes(CPhysicalGeometry& geometry, CConfig& config) {
  if (geometry.GetnPoint() != geometry.GetnPointDomain()) return false;
  HostVolumeData data;
  const bool ok = geometry.deviceMesh ? prepareResidentLaunch(geometry, data) : prepareAndLaunch(geometry, data);
  if (!ok) return false;
  if (geometry.deviceMesh && !ComputeDeviceBoundaries(geometry, config, *geometry.deviceMesh, data.view())) return false;

  const auto nPoint = geometry.GetnPoint();
  const auto nElem = geometry.GetnElem();
  const auto nEdge = geometry.GetnEdge();
  // Commit only after all temporary allocations and device checks succeeded.
  SU2_OMP(parallel for schedule(static))
  for (unsigned long i = 0; i < nElem; ++i)
    geometry.elem[i]->SetComputedCG(3, data.elementCenters.get() + 3 * i);
  SU2_OMP(parallel for schedule(static))
  for (unsigned long i = 0; i < nEdge; ++i) geometry.edges->SetNormal(i, data.edgeNormals.get() + 3 * i);
  SU2_OMP(parallel for schedule(static))
  for (unsigned long i = 0; i < nPoint; ++i) geometry.nodes->SetVolume(i, data.volumes[i]);

  config.SetDomainVolume(data.domainVolume);
  if (SU2_MPI::GetRank() == MASTER_NODE) std::cout << "Volume of the computational grid: " << data.domainVolume << ".\n";

  /* Boundary areas are part of the aspect ratio, so boundary CVs precede the final metrics. */
  if (!geometry.deviceMesh) {
    SU2_OMP_PARALLEL { geometry.SetBoundControlVolume(&config, ALLOCATE); }
    END_SU2_OMP_PARALLEL
  }
  geometry.Orthogonality = std::move(data.orthogonality);
  // FinalizeMeshQuality first accumulates boundary areas, then consumes each
  // maximum exactly once at the same index as its final ratio. Reuse storage.
  geometry.Aspect_Ratio = std::move(data.aspect);
  geometry.Volume_Ratio = std::move(data.ratio);
  CPhysicalGeometry::MeshQualityData metrics{data.surfaceArea.get(), data.areaMin.get(), geometry.Aspect_Ratio.data(),
                                             data.subVolumeMin.get(), geometry.Volume_Ratio.data()};
  geometry.FinalizeMeshQuality(&config, metrics);
  return true;
}

}  // namespace su2gpu
