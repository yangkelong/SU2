/*!
 * \file CADT_triangle_test.cpp
 * \brief CPU ADT triangle distances and nearest-face metadata.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "catch.hpp"
#include "../../../Common/include/adt/CADTElemClass.hpp"
#include "../../../Common/include/parallelization/mpi_structure.hpp"

namespace {
su2double WallDistance(vector<su2double> vertices, const array<su2double, 3>& point) {
  vector<unsigned long> connectivity{0, 1, 2}, ids{42};
  vector<unsigned short> types{5}, markers{7};
  CADTElemClass adt(3, vertices, connectivity, types, markers, ids, false);
  unsigned short marker = 0;
  unsigned long id = 0;
  int rank = -1;
  su2double distance = -1.0;
  adt.DetermineNearestElement(point.data(), distance, marker, id, rank);
  REQUIRE(marker == 7);
  REQUIRE(id == 42);
  REQUIRE(rank == SU2_MPI::GetRank());
  return distance;
}
}  // namespace

TEST_CASE("ADT triangle projection, edges and degenerate faces", "[Geometry][ADT]") {
  const vector<su2double> xyz{0, 0, 0, 2, 0, 0, 0, 2, 0};
  CHECK(WallDistance(xyz, {0.5, 0.5, -0.25}) == Approx(0.25));
  CHECK(WallDistance(xyz, {2, 2, 1}) == Approx(sqrt(3.0)));
  CHECK(WallDistance(xyz, {2, 0, 0}) == 0.0);
  CHECK(WallDistance({0, 0, 0, 0, 0, 0, 2, 0, 0}, {1, 3, 4}) == Approx(5.0));
  CHECK(WallDistance({0, 0, 0, 1, 2, 3, 2, 4, 6}, {3, 6, 9}) == Approx(sqrt(14.0)));
  CHECK(WallDistance({1, 1, 1, 1, 1, 1, 1, 1, 1}, {4, 5, 1}) == Approx(5.0));
}

#ifndef SU2_ADT_LEGACY_TRIANGLE
TEST_CASE("ADT thin triangles preserve on-edge and normal distances", "[Geometry][ADT]") {
  for (int i = 1; i <= 10; ++i) {
    for (int j = 1; j <= 10; ++j) {
      const vector<su2double> xyz{0, 0, 0, 2, 0, i * 1.e-8, 2, 2.e-7, j * 1.e-8};
      CHECK(WallDistance(xyz, {0.4, 4.e-8, j * 2.e-9}) < 1.e-20);
    }
  }
  for (const auto scale : {1.e-90, 1.0, 1.e90}) {
    const vector<su2double> xyz{0, 0, 0, 2 * scale, 0, 0, 2 * scale, 2.e-7 * scale, 0};
    const auto distance = WallDistance(xyz, {1.2 * scale, 7.e-8 * scale, 1.e-9 * scale});
    CHECK(fabs(distance / scale - 1.e-9) < 1.e-20);
  }
}
#endif
