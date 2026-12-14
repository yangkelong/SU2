/*!
 * \file cuda_graph_partition_tests.cpp
 * \brief Exercise the host partitioner without a CUDA device.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "catch.hpp"
#include "../../../SU2_CFD/src/solvers/su2_graph_partition.hpp"

TEST_CASE("CUDA partition minimizes distinct remote nodes on a shuffled path", "[CUDA][Partition]") {
  // A path and one isolated point. Numbering interleaves the halves.
  su2gpu::Mesh mesh;
  mesh.volume.resize(9, 1.0);
  mesh.boundary.resize(10);
  mesh.row.push_back(0);
  const unsigned path[] = {0, 4, 1, 5, 2, 6, 3, 7, 8};
  for (unsigned i = 1; i < 8; ++i) mesh.edges.push_back({path[i - 1], path[i], {}});
  mesh.coord.resize(18);
  for (unsigned i = 0; i < 9; ++i) {
    mesh.coord[2 * path[i]] = i;
    int e = 0;
    for (const auto& edge : mesh.edges) {
      ++e;
      if (edge.left == i) mesh.incident.push_back(e);
      if (edge.right == i) mesh.incident.push_back(-e);
    }
    mesh.row.push_back(mesh.incident.size());
  }
  su2gpu::graph::Cost before, after;
  for (unsigned p : {2u, 3u, 4u, 9u}) {
    auto order = su2gpu::graph::Bisection<2>(mesh, p).run(true, before, after);
    CHECK(after.ghosts <= before.ghosts);
    if (p == 2) {
      CHECK(before.cuts == 7);
      CHECK(before.ghosts == 8);
      CHECK(after.cuts == 1);
      CHECK(after.ghosts == 2);
    }
    std::sort(order.begin(), order.end());
    for (unsigned i = 0; i < 9; ++i) CHECK(order[i] == i);
  }
  // Exercise component restart with a single seed and no edges.
  mesh.edges.clear();
  mesh.incident.clear();
  mesh.row.assign(10, 0);
  auto order = su2gpu::graph::Bisection<2>(mesh, 3).run(true, before, after);
  CHECK(std::is_sorted(order.begin(), order.end()));
  CHECK(after.ghosts == 0);
  su2gpu::Face f{};
  f.kind = su2gpu::Boundary::Periodic;
  f.node = 0;
  f.neighbor = 8;
  mesh.faces = {f, f};
  const auto cost = su2gpu::graph::cost(mesh, order, 3);
  CHECK(cost.ghosts == 1);
}
