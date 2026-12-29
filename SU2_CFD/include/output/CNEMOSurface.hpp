/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

namespace su2gpu::nemo {
// Unnormalised, rank-local integrals in MARKER_ANALYZE order. The existing
// output code owns MPI reductions, normalization, scaling and derived values.
struct SurfaceIntegral {
  enum : unsigned { area, mass, absMass, mach, temperature, density, enthalpy,
                    normal, stream2, transverse2, pressure, totalT, totalP, count };
  double data[count];
};
}
