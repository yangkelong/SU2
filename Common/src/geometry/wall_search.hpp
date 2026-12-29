/*!
 * \file wall_search.hpp
 * \brief Identical cuBQL traversal callback for CPU reference tests and GPU queries.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include "wall_distance.hpp"
#include "cuBQL/bvh.h"
#if defined(__CUDACC__) && !defined(CUBQL_USE_LEGACY_POINT_TRAVERSAL)
#include "cuBQL/queries/pointData/findClosest.h"
#endif
#include "cuBQL/traversal/shrinkingRadiusQuery.h"

namespace su2wall {

inline bool SafeDepth(unsigned depth) {
  return depth < cuBQL::detail::binaryTraversalStackSize;
}

inline __cubql_both void NearestFace(const cuBQL::BinaryBVH<double, 3>& bvh, const Face* faces,
                                     const cuBQL::box_t<double, 3>* boxes, const double* point, Hit& hit) {
  double best2 = cuBQL::open_range_upper<double>();
  double bestLower2 = best2;
  double bestUpper2 = best2;
  int bestIndex = -1;

  const auto visit = [&](uint32_t index) -> double {
    const Face& face = faces[index];
    const auto& lower = boxes[index].lower;
    const auto& upper = boxes[index].upper;

    double possibleMinDist2 = 0.0;
    double guaranteedMinDist2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      const double toLower = point[d] - lower[d];
      const double toUpper = point[d] - upper[d];
      const double possible = (toLower < 0.0 ? toLower : 0.0) + (toUpper > 0.0 ? toUpper : 0.0);
      possibleMinDist2 += possible * possible;

      const double lowerDistance = fabs(toLower);
      const double upperDistance = fabs(toUpper);
      const double guaranteed = lowerDistance > upperDistance ? lowerDistance : upperDistance;
      guaranteedMinDist2 += guaranteed * guaranteed;
    }

    const double distance2 = Distance2(face, point);
    if (Prefer(distance2, possibleMinDist2, guaranteedMinDist2, static_cast<int>(index), best2,
               bestLower2, bestUpper2, bestIndex)) {
      best2 = distance2;
      bestLower2 = possibleMinDist2;
      bestUpper2 = guaranteedMinDist2;
      bestIndex = static_cast<int>(index);
    }
    // Keep candidates tied within the rounding of the squared culling radius.
    return nextafter(best2, cuBQL::open_range_upper<double>());
  };

  const cuBQL::vec_t<double, 3> queryPoint(point[0], point[1], point[2]);
#if defined(__CUDA_ARCH__) && !defined(CUBQL_USE_LEGACY_POINT_TRAVERSAL)
  // Reuse cuBQL's FP64 single-loop traversal, with the exact SU2 face
  // projection and tie rules instead of the point-distance callback.
  double radius = cuBQL::open_range_upper<double>();
  auto leaf = [&](const uint32_t* ids, int count) {
    for (int j = 0; j < count; ++j) radius = visit(ids[j]);
  };
  cuBQL::points::detail::traverseDouble<cuBQL::BoxDistanceMode::Conservative>(bvh, queryPoint, radius, leaf);
#else
  cuBQL::shrinkingRadiusQuery::forEachPrim(visit, bvh, queryPoint, cuBQL::open_range_upper<double>(),
                                           cuBQL::BoxDistanceMode::Conservative);
#endif

  hit.distance = sqrt(best2);
  hit.face = bestIndex;
}

}  // namespace su2wall
