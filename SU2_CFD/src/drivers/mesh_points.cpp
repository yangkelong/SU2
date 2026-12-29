/*!
 * \file mesh_points.cpp
 * \brief Build compressed point adjacency directly from hexahedral corner indices.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "mesh_points.hpp"
#include "../../../Common/include/geometry/CPhysicalGeometry.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

namespace su2gpu {
namespace {

// Parallel first touch avoids serial page faults during pageable D2H copies.
// Partial coverage is fine. This is a performance hint, not initialization.
template <typename T>
void TouchPages(T* data, size_t count) {
  constexpr size_t stride = 4096 / sizeof(T);
  SU2_OMP(parallel for schedule(static) if(count >= 65536))
  for (size_t i = 0; i < count; i += stride) data[i] = 0;
}

bool BuildHostGraph(const uint32_t* corners, int nPoints, int nCorners, detail::PointGraph graph) {
  // Count, scan and scatter in input order. Store the corner position until
  // the neighbor list has been derived, avoiding a second search in the cell.
  auto* rows = graph.cellOffsets;
  std::fill_n(rows, nPoints + 1, 0);
  for (int k = 0; k < nCorners; ++k) ++rows[corners[k] + 1];
  std::partial_sum(rows, rows + nPoints + 1, rows);
  std::unique_ptr<int32_t[]> cursor(new int32_t[nPoints]);
  std::copy_n(rows, nPoints, cursor.get());
  for (int k = 0; k < nCorners; ++k) graph.cells[cursor[corners[k]]++] = k;

  std::unique_ptr<uint32_t[]> scratch(new uint32_t[3 * nCorners]);
  graph.offsets[0] = 0;
  int invalid = 0;
  SU2_OMP(parallel for schedule(static) reduction(|:invalid))
  for (int i = 0; i < nPoints; ++i) {
    const auto count = rows[i + 1] - rows[i];
    if (count < 1 || count > 128) {
      invalid = 1;
      continue;
    }
    graph.offsets[i + 1] = detail::MakeNeighborRow(corners, graph.cells + rows[i], count, scratch.get() + 3 * rows[i]);
  }
  if (invalid) return false;
  std::partial_sum(graph.offsets, graph.offsets + nPoints + 1, graph.offsets);
  SU2_OMP(parallel for schedule(static))
  for (int i = 0; i < nPoints; ++i)
    std::copy_n(scratch.get() + 3 * rows[i], graph.offsets[i + 1] - graph.offsets[i], graph.neighbors + graph.offsets[i]);
  return true;
}

}  // namespace

bool BuildPointConnectivity(CPhysicalGeometry& geometry) {
  const auto n = geometry.GetnPoint();
  const auto cells = geometry.GetnElem();
  constexpr auto limit = std::numeric_limits<int32_t>::max();
  if (!n || n >= limit || n != geometry.GetnPointDomain() || !cells || cells != geometry.GetnElemHexa() ||
      cells > limit / 24) return false;
  const char* mode = std::getenv("SU2_CUDA_MESH_POINTS");
  const bool cpu = mode && !std::strcmp(mode, "CPU");
  if (mode && !cpu && std::strcmp(mode, "GPU") && std::strcmp(mode, "1")) return false;
  try {
    const int nCorners = cells * 8;
    std::unique_ptr<uint32_t[]> corners(new uint32_t[nCorners]);
    int invalid = 0;
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (unsigned long i = 0; i < cells; ++i) {
      const auto* cell = geometry.elem[i];
      if (!cell || cell->GetVTK_Type() != HEXAHEDRON || cell->GetnNodes() != 8) {
        invalid = 1;
        continue;
      }
      for (int j = 0; j < 8; ++j) {
        const auto point = cell->GetNode(j);
        if (point >= n) invalid = 1;
        for (int k = 0; k < j; ++k)
          if (corners[8 * i + k] == point) invalid = 1;
        corners[8 * i + j] = point;
      }
    }
    if (invalid) return false;

    su2vector<su2int> cellRows(n + 1), incidence(nCorners);
    su2vector<su2uint> pointRows(n + 1);
    std::unique_ptr<uint32_t[]> neighbors(new uint32_t[3 * nCorners]);
    detail::PointGraph graph{cellRows.data(), incidence.data(), pointRows.data(), neighbors.get()};
    if (!cpu) {
      TouchPages(graph.cellOffsets, n + 1);
      TouchPages(graph.cells, nCorners);
      TouchPages(graph.offsets, n + 1);
      // Six neighbors per interior point is typical. Touch at most one
      // entry per corner to avoid committing the full worst-case buffer.
      TouchPages(graph.neighbors, std::min<size_t>(6 * n, nCorners));
    }
    const bool ok = cpu ? BuildHostGraph(corners.get(), n, nCorners, graph)
                        : detail::BuildDeviceGraph(corners.get(), n, nCorners, graph);
    if (!ok || cellRows(n) != nCorners || pointRows(n) > 3u * nCorners) return false;
    su2vector<su2uint> points(pointRows(n));
    SU2_OMP(parallel for schedule(static))
    for (unsigned long k = 0; k < pointRows(n); ++k) points(k) = neighbors[k];

    geometry.nodes->SetConnectivityForRCM(CCompressedSparsePatternL(std::move(cellRows), std::move(incidence)),
                                           CCompressedSparsePatternUL(std::move(pointRows), std::move(points)));
    std::cout << "CUDA mesh: " << (cpu ? "CPU" : "GPU") << " point CSR, permuting rows during RCM." << std::endl;
    return true;
  } catch (const std::bad_alloc&) {
    return false;
  }
}
}  // namespace su2gpu
