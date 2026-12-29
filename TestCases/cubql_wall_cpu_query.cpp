/*!
 * \file cubql_wall_cpu_query.cpp
 * \brief CPU-only cuBQL backend for offline tests. Never link into the production solver.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../Common/src/geometry/wall_distance.hpp"
#include "cuBQL/bvh.h"
#include "cuBQL/builder/cpu.h"
#include "../Common/src/geometry/wall_search.hpp"
#include <cmath>
#include <limits>
#include <vector>

namespace su2wall {
bool Query(const Face* faces, int nFaces, const double* xyz, std::size_t count, int devices, Hit* hits) {
  if (!count) return true;
  if (!faces || nFaces <= 0 || !xyz || !hits || devices < 1) return false;
  std::vector<cuBQL::box_t<double,3>> boxes(nFaces);
  for (int i = 0; i < nFaces; ++i) {
    double lo[3], hi[3];
    Bounds(faces[i], lo, hi);
    for (int d = 0; d < 3; ++d) {
      boxes[i].lower[d] = lo[d];
      boxes[i].upper[d] = hi[d];
    }
  }
  cuBQL::BinaryBVH<double,3> tree{};
  cuBQL::cpuBuilder(tree, boxes.data(), nFaces, cuBQL::BuildConfig());
  bool valid = SafeDepth(tree.maxDepth);
  for (std::size_t i = 0; i < count && valid; ++i) {
    NearestFace(tree, faces, boxes.data(), xyz + 3 * i, hits[i]);
    valid = hits[i].face >= 0 && hits[i].face < nFaces;
  }
  cuBQL::cpu::freeBVH(tree);
  return valid;
}
}  // namespace su2wall
