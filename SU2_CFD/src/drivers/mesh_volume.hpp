/*!
 * \file mesh_volume.hpp
 * \brief POD interface for CUDA dual control-volume construction.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#pragma once

#include <cstdint>

class CPhysicalGeometry;
class CConfig;

namespace su2gpu {

struct VolumeMeshView {
  const double* coordinates;
  const std::uint32_t* connectivity;
  const std::uint32_t* edgeNodes;
  const std::uint32_t* elementOffsets;
  const std::uint32_t* pointElements;
  const std::uint32_t* edgeOffsets;
  const std::uint32_t* pointEdges;
  std::uint32_t nPoint;
  std::uint32_t nElem;
  std::uint32_t nEdge;
  double epsilonSquared;
  double pi;
};

struct VolumeResultView {
  double* elementCenters;
  double* edgeNormals;
  double* volumes;
  double* orthogonality;
  double* surfaceArea;
  double* areaMin;
  double* areaMax;
  double* subVolumeMin;
  double* subVolumeMax;
};

namespace detail {

/* Uses the current CUDA device and the default stream. All pointers are host pointers. */
bool LaunchVolumeKernels(const VolumeMeshView& mesh, const VolumeResultView& result);

/* Uses allocated device inputs and outputs. */
bool LaunchVolumeKernelsResident(const VolumeMeshView& mesh, const VolumeResultView& result);

}  // namespace detail

/*
 * Computes a 3D all-hexahedral fine grid, including boundary control volumes
 * and mesh-quality statistics. Returns false before modifying the geometry
 * when the path is unsupported or CUDA fails, so the caller can use the CPU
 * implementations. On success, SetBoundControlVolume(ALLOCATE) has already
 * been called and must not be repeated by the caller.
 */
bool ComputeVolumes(CPhysicalGeometry& geometry, CConfig& config);

}  // namespace su2gpu
