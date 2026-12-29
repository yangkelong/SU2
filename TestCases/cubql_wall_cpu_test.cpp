/*!
 * \file cubql_wall_cpu_test.cpp
 * \brief CPU-only double-precision wall distance comparison with SU2's original ADT.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../Common/include/adt/CADTElemClass.hpp"
#include "../Common/include/option_structure.hpp"
#include "../Common/include/parallelization/mpi_structure.hpp"
#include "../Common/src/geometry/wall_search.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using su2wall::Face;
using su2wall::Hit;

namespace {
void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void compare(const std::vector<Face>& faces, const std::vector<double>& points) {
  std::vector<double> coords;
  std::vector<unsigned long> connectivity, elements;
  std::vector<unsigned short> types, markers;
  for (auto& face : faces) {
    types.push_back(face.n == 3 ? TRIANGLE : QUADRILATERAL);
    elements.push_back(elements.size());
    markers.push_back(static_cast<unsigned short>(elements.size()));
    for (int j = 0; j < face.n; ++j) {
      connectivity.push_back(coords.size() / 3);
      coords.insert(coords.end(), face.xyz[j], face.xyz[j] + 3);
    }
  }
  CADTElemClass adt(3, coords, connectivity, types, markers, elements, false);
  std::vector<Hit> hits(points.size() / 3);
  check(su2wall::Query(faces.data(), static_cast<int>(faces.size()), points.data(), hits.size(), 1, hits.data()),
        "host traversal failed");
  double maximum = 0;
  for (size_t i = 0; i < hits.size(); ++i) {
    double distance;
    int rank;
    unsigned short marker;
    unsigned long element;
    adt.DetermineNearestElement(points.data() + 3 * i, distance, marker, element, rank);
    const double error = std::abs(distance - hits[i].distance);
    if (!su2wall::DistancesMatch(distance, hits[i].distance) || hits[i].face != static_cast<int>(element) ||
        rank != 0 || marker != element + 1) {
      std::cerr << "query " << i << " ADT " << distance << " face " << element
                << " cuBQL CPU " << hits[i].distance << " face " << hits[i].face << std::endl;
      throw std::runtime_error("nearest face mismatch");
    }
    maximum = std::max(maximum, error);
  }
  std::cout << "PASS " << faces.size() << " faces, " << hits.size()
            << " points, max absolute distance error " << maximum << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
  SU2_MPI::Init(&argc, &argv);
  int status = 0;
  try {
    check(su2wall::SafeDepth(63) && !su2wall::SafeDepth(64), "unsafe traversal depth accepted");
    const Face tri{{{0., 0., 0.}, {1., 0., 0.}, {0., 1., 0.}}, 3};
    const Face quad{{{0., 0., 0.}, {1., 0., 0.}, {1., 1., .5}, {0., 1., 0.}}, 4};
    const double onSurface[3] = {.5, .5, .125};
    check(su2wall::Distance2(quad, onSurface) < 1.e-26, "bilinear surface was triangulated");
    auto collapsed = tri;
    collapsed.xyz[1][0] = 0;
    check(su2wall::Distance2(collapsed, onSurface) == .265625, "collapsed triangle edge distance");
    const Face skinny{{{19., -1.e-7, 8.412633582259204e-8}, {21., -1.e-7, 6.336378600685994e-8},
                       {21., 1.e-7, 4.3710241902074405e-8}}, 3};
    const double nearEdge[3] = {19.4, -6.e-8, 7.604311703848852e-8};
    const auto d2 = su2wall::Distance2(skinny, nearEdge);
    check(std::isfinite(d2) && d2 >= 0., "invalid skinny triangle distance");
#ifndef SU2_ADT_LEGACY_TRIANGLE
    check(d2 < 1.e-36, "unstable skinny triangle projection");
#endif
    Hit hit{};
    check(su2wall::Query(&skinny, 1, nearEdge, 1, 1, &hit) && hit.face == 0,
          "skinny triangle did not complete on the selected backend");
    const double outside[] = {2., 0., 0.};
    check(su2wall::Distance2(tri, outside) == 1., "triangle exterior projection");
    check(su2wall::Prefer(1, .2, 2, 0, 1, .1, 3, 1), "lower bound tie rule");
    check(su2wall::Prefer(1, .2, 3, 0, 1, .2, 2, 1), "upper bound tie rule");
    check(su2wall::Prefer(1, .2, 3, 2, 1, .2, 3, 1), "global face tie rule");
    const std::vector<double> probes{0.,0.,0., .25,.25,1., .5,.5,.125, 1.,1.,0., 1.,0.,1., -1.,-.5,0.};
    compare({tri}, probes);
    compare({quad}, probes);
    compare({tri, tri}, probes);
    compare({tri, quad}, probes);
    std::vector<Face> faces;
    for (int i = 0; i < 64; ++i) {
      Face face = i % 2 ? tri : quad;
      for (int j = 0; j < face.n; ++j) {
        face.xyz[j][0] += 1.1 * (i % 8);
        face.xyz[j][1] += 1.1 * (i / 8);
        face.xyz[j][2] += .01 * (i % 3);
      }
      faces.push_back(face);
    }
    std::mt19937 engine(20261218);
    std::uniform_real_distribution<double> xy(-1., 10.), z(-3., 3.);
    std::vector<double> points;
    for (int i = 0; i < 20000; ++i) points.insert(points.end(), {xy(engine), xy(engine), z(engine)});
    compare(faces, points);
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    status = 1;
  }
  SU2_MPI::Finalize();
  return status;
}
