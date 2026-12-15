/*!
 * \file ducros.hpp
 * \brief Common compression sensor for FD_DUCROS on the CPU and GPU.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

#include <cfloat>

namespace SU2Numerics {
/*--- The ratio can be near one even in uniform flow when Green-Gauss
 * contributions cancel to roundoff. Compare the velocity variation across
 * the local mesh spacing to a roundoff bound for the velocity stencil.
 * Expansion is discarded by the nonnegative stencil maximum anyway. ---*/
template <class Scalar>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Scalar FDCompression(const Scalar& divergence, const Scalar& vorticity,
                            const Scalar& velocitySquared, const Scalar& spacing) {
  if (divergence >= 0.0) return 0.0;
  constexpr double noise = 64.0 * DBL_EPSILON;
  const Scalar magnitude = vorticity - divergence;
  const Scalar variation = magnitude * spacing;
  if (spacing > 0.0 && variation * variation <= (noise * noise) * velocitySquared) return 0.0;
  return -divergence / (magnitude + 1e-20);
}
}  // namespace SU2Numerics
