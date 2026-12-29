/*!
 * \file mesh_faces.hpp
 * \brief CUDA matching of triangular and quadrilateral cell faces.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#pragma once

#include <cstdint>

class CGeometry;

namespace su2gpu {

/* Host-packed, orientation-independent storage for three- and four-node faces.
 * Triangle entries have UINT32_MAX in node 3. All other entries are point ids. */
struct FaceBatch {
  const std::uint32_t* nodes;
  std::uint32_t face_count;
  std::int32_t* neighbor_faces;
};

bool MatchFaces(CGeometry& geometry);

/* Implemented by nvcc. On success, neighbor_faces contains original face ids,
 * or -1 for unmatched faces. On failure, the output array is unspecified. */
bool MatchFaceBatch(const FaceBatch& batch) noexcept;

}  // namespace su2gpu
