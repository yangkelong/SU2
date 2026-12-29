/*!
 * \file wall_types.hpp
 * \brief Double precision wall queries shared by SU2 and cuBQL.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

class CGeometry;
class CConfig;

namespace su2wall {

struct Face {
  double xyz[4][3];
  int n;  // 3 or 4
};

// Keep geometry preparation independent of CUDA headers and of the optional
// cuBQL library. The solver owns both device arrays, including halo points.
struct DeviceWall {
  using Source = std::vector<Face>;
  std::vector<Source> sources;
  using QueryFn = bool (*)(const Face*, int, const double*, std::size_t, double*, bool, void*);
  QueryFn query;
};

bool QueryDevice(const Face* faces, int nFaces, const double* deviceXYZ, std::size_t count,
                 double* deviceDistance, bool merge, void* solverStream);

struct Hit {
  double distance;  // Euclidean distance
  int face;         // zero-based global face index for the source zone
};

inline bool DistancesMatch(double first, double second) {
  if (!std::isfinite(first) || !std::isfinite(second)) return false;
  const double scale = std::max(1.0, std::max(std::fabs(first), std::fabs(second)));
  return std::fabs(first - second) <= 32.0 * std::numeric_limits<double>::epsilon() * scale;
}

// The host provides finite xyz triples and packed triangles or quadrilaterals.
// All arrays are host-resident. devices=1 keeps the current device.
bool Query(const Face* faces, int nFaces, const double* xyz, std::size_t count, int devices, Hit* hits);

// For one time instance, commit closest-wall distances and IDs only on collective success.
// The caller initializes distances and handles empty domains and roughness.
bool TryWallDistance(const CConfig* const* configs, CGeometry**** geometry, int instance,
                     const unsigned char* needed, int zones, bool verify, bool& allEmpty);

}  // namespace su2wall
