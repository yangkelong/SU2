/*!
 * \file cuda_mesh_faces_test.cu
 * \brief Standalone tests of GPU element face pairing.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "../SU2_CFD/src/drivers/mesh_faces.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
  constexpr auto tri = UINT32_MAX;
  const std::uint32_t nodes[] = {5, 1, 3, tri, 5, 1, 3, 0, 3, 1, 5, tri, 1, 5, 3, 7,
                                 5, 3, 7, 1,   1, 3, 6, tri, 8, 9, 7, 6,   3, 0, 1, 5};
  const std::int32_t expected[] = {2, 7, 0, 4, 3, -1, -1, 1};
  std::vector<std::int32_t> pairs(8);
  if (!su2gpu::MatchFaceBatch({nodes, 8, pairs.data()}) ||
      !std::equal(pairs.begin(), pairs.end(), expected)) return 1;

  // A shared face of three cells cannot represent a unique neighbor.
  const std::uint32_t triple[] = {1, 2, 3, 4, 4, 3, 2, 1, 2, 3, 4, 1};
  const std::uint32_t duplicate[] = {1, 2, 2, 4};
  const std::uint32_t incomplete[] = {1, 2, tri, tri};
  if (su2gpu::MatchFaceBatch({triple, 3, pairs.data()}) ||
      su2gpu::MatchFaceBatch({duplicate, 1, pairs.data()}) ||
      su2gpu::MatchFaceBatch({incomplete, 1, pairs.data()}) ||
      su2gpu::MatchFaceBatch({nullptr, 1, pairs.data()})) return 2;
  std::puts("PASS: CUDA triangular/quad face matching and rejection of malformed faces");
}
