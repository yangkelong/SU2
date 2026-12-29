/*!
 * \file mesh_faces.cpp
 * \brief CUDA matching of triangular and quadrilateral cell faces.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "mesh_faces.hpp"

#include "../../../Common/include/geometry/CGeometry.hpp"

#include <climits>
#include <memory>
#include <new>
#include <vector>

namespace su2gpu {

bool MatchFaces(CGeometry& geometry) {
  const auto cells = geometry.GetnElem();
  const auto points = geometry.GetnPoint();
  if (geometry.GetnDim() != 3 || !cells || !geometry.elem || cells > INT_MAX || points > UINT32_MAX) return false;

  try {
    std::vector<unsigned> offsets(cells + 1);
    for (unsigned long i = 0; i < cells; ++i) {
      const auto* cell = geometry.elem[i];
      if (!cell || !cell->GetnFaces() || offsets[i] > INT_MAX - cell->GetnFaces()) return false;
      offsets[i + 1] = offsets[i] + cell->GetnFaces();
    }

    /*--- Keep original face IDs across the GPU sort. The owner table avoids
     a binary search per face during validation and writeback. ---*/
    const auto count = offsets.back();
    std::unique_ptr<std::uint32_t[]> nodes(new std::uint32_t[4ul * count]);
    std::unique_ptr<unsigned[]> owners(new unsigned[count]);
    std::unique_ptr<std::int32_t[]> pairs(new std::int32_t[count]);
    int invalid = 0;
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (unsigned long i = 0; i < cells; ++i) {
      const auto* cell = geometry.elem[i];
      for (unsigned short j = 1; j < cell->GetnNodes(); ++j)
        for (unsigned short k = 0; k < j; ++k)
          if (cell->GetNode(j) == cell->GetNode(k)) invalid = 1;
      for (unsigned short f = 0; f < cell->GetnFaces(); ++f) {
        const unsigned id = offsets[i] + f;
        owners[id] = i;
        const auto n = cell->GetnNodesFace(f);
        if ((n != 3 && n != 4) || cell->GetNeighbor_Elements(f) != -1) {
          invalid = 1;
          continue;
        }
        auto* packed = nodes.get() + 4ul * id;
        packed[3] = UINT32_MAX;
        for (unsigned short j = 0; j < n; ++j) {
          const auto local = cell->GetFaces(f, j);
          if (local >= cell->GetnNodes() || cell->GetNode(local) >= points) {
            invalid = 1;
            break;
          }
          packed[j] = cell->GetNode(local);
        }
      }
    }
    if (invalid || !MatchFaceBatch({nodes.get(), count, pairs.get()})) return false;

    /*--- A fallback must see an entirely unmodified mesh. ---*/
    SU2_OMP(parallel for schedule(static) reduction(|:invalid))
    for (unsigned id = 0; id < count; ++id) {
      const auto other = pairs[id];
      if (other == -1) continue;
      if (other < 0 || static_cast<unsigned>(other) >= count || owners[other] == owners[id] ||
          pairs[other] != static_cast<int>(id)) {
        invalid = 1;
        continue;
      }
      if (id > static_cast<unsigned>(other)) continue;

      // Like FindFace, require the face to be the entire intersection of
      // the cells. Duplicate cells or extra shared vertices are ambiguous.
      const auto* left = geometry.elem[owners[id]];
      const auto* right = geometry.elem[owners[other]];
      unsigned shared = 0;
      for (unsigned short j = 0; j < left->GetnNodes(); ++j)
        for (unsigned short k = 0; k < right->GetnNodes(); ++k)
          shared += left->GetNode(j) == right->GetNode(k);
      if (shared != left->GetnNodesFace(id - offsets[owners[id]])) invalid = 1;
    }
    if (invalid) return false;

    SU2_OMP(parallel for schedule(static))
    for (unsigned long i = 0; i < cells; ++i) {
      auto* cell = geometry.elem[i];
      for (unsigned short f = 0; f < cell->GetnFaces(); ++f) {
        const auto other = pairs[offsets[i] + f];
        if (other >= 0) cell->SetNeighbor_Elements(owners[other], f);
      }
    }
    return true;
  } catch (const std::bad_alloc&) {
    return false;
  }
}

}  // namespace su2gpu
