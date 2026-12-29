/*!
 * \file device_mesh.hpp
 * \brief Shared device-resident geometry for preprocessing and the resident flow solver.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include "../../include/solvers/CEulerGPU.hpp"

class CPhysicalGeometry;
class CConfig;

namespace su2gpu {

struct VolumeResultView;

struct DeviceMesh {
  DeviceMesh() = default;
  DeviceMesh(const DeviceMesh&) = delete;
  DeviceMesh& operator=(const DeviceMesh&) = delete;

  void* stream = nullptr;
  std::vector<void*> allocations;

  std::uint32_t points = 0, elements = 0, edges = 0, incidences = 0, dimension = 3;
  double* coordinates = nullptr;
  std::uint32_t* connectivity = nullptr;
  std::int32_t* cellOffsets = nullptr;
  std::int32_t* pointCells = nullptr;
  std::uint32_t* pointOffsets = nullptr;
  std::uint32_t* pointNeighbors = nullptr;

  std::uint32_t* boundaryNodes = nullptr;
  std::uint32_t* boundaryDomains = nullptr;
  std::uint32_t boundaryCount = 0;
  std::uint32_t* vertexNodes = nullptr;
  std::uint32_t* normalNeighbors = nullptr;
  std::uint32_t vertexCount = 0;
  double* vertexNormals = nullptr;

  std::uint32_t* edgeNodes = nullptr;
  std::uint32_t* pointEdges = nullptr;
  std::int32_t* incident = nullptr;
  Edge* solverEdges = nullptr;
  std::vector<Edge> hostEdges;
  std::vector<unsigned> hostRow;
  std::vector<int> hostIncident;

  double* elementCenters = nullptr;
  double* edgeNormals = nullptr;
  double* volumes = nullptr;
  double* orthogonality = nullptr;
  double* surfaceArea = nullptr;
  double* areaMin = nullptr;
  double* areaMax = nullptr;
  double* subVolumeMin = nullptr;
  double* subVolumeMax = nullptr;
  double* curvature = nullptr;
  double* sharpDistance = nullptr;

  bool permuted = false;
  bool edgesReady = false;
  bool volumesReady = false;

  ~DeviceMesh();
};

std::shared_ptr<DeviceMesh> CreateDeviceMesh(CPhysicalGeometry& geometry, const CConfig& config);
bool PermuteDeviceMesh(DeviceMesh& mesh, const std::vector<unsigned long>& order);
bool CheckDeviceOrientation(CPhysicalGeometry& geometry, const CConfig& config, DeviceMesh& mesh);
bool BuildDeviceEdges(CPhysicalGeometry& geometry, DeviceMesh& mesh);
bool AllocateVolumeResults(DeviceMesh& mesh);
bool FinalizeDeviceEdges(DeviceMesh& mesh, const double* normals);
bool ComputeDeviceBoundaries(CPhysicalGeometry& geometry, const CConfig& config, DeviceMesh& mesh,
                             const VolumeResultView& results);
bool ComputeDeviceCurvature(CPhysicalGeometry& geometry, DeviceMesh& mesh);
void ReleaseDeviceMeshWorkspace(DeviceMesh& mesh);

}  // namespace su2gpu
