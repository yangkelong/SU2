/*!
 * \file cuda_mesh_points_test.cu
 * \brief Compare both CSR tables with an independent explicit edge list.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "../SU2_CFD/src/drivers/mesh_points.hpp"

#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
void Check(const std::vector<uint32_t>& corners, int n, bool valid) {
  constexpr int edges[][2] = {{0,1}, {1,2}, {2,3}, {3,0}, {4,5}, {5,6}, {6,7}, {7,4}, {0,4}, {1,5}, {2,6}, {3,7}};
  std::vector<std::vector<int32_t>> cells(n);
  std::vector<std::set<uint32_t>> neighbors(n);
  for (size_t k = 0; k < corners.size(); k += 8) {
    for (int j = 0; j < 8; ++j) cells.at(corners[k + j]).push_back(k / 8);
    for (const auto& edge : edges) {
      const auto a = corners[k + edge[0]], b = corners[k + edge[1]];
      neighbors[a].insert(b);
      neighbors[b].insert(a);
    }
  }
  std::vector<int32_t> offsets(n + 1), incidence(corners.size());
  std::vector<uint32_t> rows(n + 1), points(3 * corners.size());
  su2gpu::detail::PointGraph graph{offsets.data(), incidence.data(), rows.data(), points.data()};
  if (su2gpu::detail::BuildDeviceGraph(corners.data(), n, corners.size(), graph) != valid)
    throw std::runtime_error("Unexpected point CSR validation result");
  if (!valid) return;
  size_t ci = 0, pi = 0;
  if (offsets[0] || rows[0]) throw std::runtime_error("Nonzero first offset");
  for (int i = 0; i < n; ++i) {
    ci += cells[i].size();
    pi += neighbors[i].size();
    if (offsets[i + 1] != ci || rows[i + 1] != pi ||
        !std::equal(cells[i].begin(), cells[i].end(), incidence.begin() + offsets[i]) ||
        !std::equal(neighbors[i].begin(), neighbors[i].end(), points.begin() + rows[i]))
      throw std::runtime_error("Incorrect point-to-cell or point-to-point row");
  }
}
}  // namespace

int main() {
  const std::vector<uint32_t> pair{9,2,5,0, 8,3,1,6, 8,3,1,6, 4,7,10,11};
  Check(pair, 12, true);
  Check(pair, 13, false);  // One unused vertex.
  std::vector<uint32_t> fan;
  for (int i = 0; i < 129; ++i) {
    fan.push_back(0);
    for (int j = 1; j < 8; ++j) fan.push_back(7 * i + j);
    if (i == 127)
      for (int repeat = 0; repeat < 5; ++repeat) Check(fan, 1 + 128 * 7, true);
  }
  Check(fan, 1 + 129 * 7, false);
  std::cout << "PASS point CSR: shared face, nonmonotone IDs, repeated rows, unused vertex, 128/129 incident cells\n";
}
