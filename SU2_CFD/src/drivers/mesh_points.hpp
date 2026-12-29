/*!
 * \file mesh_points.hpp
 * \brief Deterministic point connectivity for a locally owned hexahedral mesh.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once
#include <cstdint>

class CPhysicalGeometry;

namespace su2gpu {
bool BuildPointConnectivity(CPhysicalGeometry& geometry);

namespace detail {
struct PointGraph {
  int32_t* cellOffsets;
  int32_t* cells;
  uint32_t* offsets;
  uint32_t* neighbors;
};

bool BuildDeviceGraph(const uint32_t* corners, int nPoints, int nCorners, PointGraph graph);

#ifdef __CUDACC__
#define SU2_POINT_HD __host__ __device__
#else
#define SU2_POINT_HD
#endif

// A hexahedron has two rings of four vertices. Each corner has two
// neighbors in its ring and one on the opposite ring, never a diagonal.
SU2_POINT_HD inline uint32_t NeighborCorner(uint32_t slot, unsigned side) {
  if (side == 2) return slot ^ 4u;
  return (slot & ~3u) | ((slot + (side == 0 ? 1u : 3u)) & 3u);
}

// Small sorted sets are private to one point. Capacity is three times its
// incidence count. No allocation or atomic insertion into the neighbor row.
SU2_POINT_HD inline int MakeNeighborRow(const uint32_t* corners, int32_t* slots, int count, uint32_t* neighbors) {
  int size = 0;
  for (int k = 0; k < count; ++k) {
    const uint32_t slot = slots[k];
    slots[k] = slot / 8;
    for (unsigned side = 0; side < 3; ++side) {
      const auto point = corners[NeighborCorner(slot, side)];
      int pos = 0;
      while (pos < size && neighbors[pos] < point) ++pos;
      if (pos < size && neighbors[pos] == point) continue;
      for (int j = size; j > pos; --j) neighbors[j] = neighbors[j - 1];
      neighbors[pos] = point;
      ++size;
    }
  }
  return size;
}
#undef SU2_POINT_HD
}  // namespace detail
}  // namespace su2gpu
