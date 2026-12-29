/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

namespace su2nemo {

enum class SpeciesFace { Unchanged, Limited, Invalid };

/* Bound the extrapolated mass fractions relative to the donor composition.
 * The operation is the identity on small slopes. Outside the central band
 * a C1 rational continuation limits BOTH signs: a vanishing donor cannot
 * supply a finite outgoing flux even for a large positive extrapolation.
 * Only the partial densities change. Use the independently reconstructed
 * mixture density for closure and leave the numerical flux shared by the two cells.
 */
template <class Scalar>
#ifdef __CUDACC__
__host__ __device__
#endif
inline SpeciesFace LimitSpecies(const Scalar* donor, Scalar* face, unsigned rho, unsigned count) {
  if (!(donor[rho] > 0) || !(face[rho] > 0)) return SpeciesFace::Invalid;
  const Scalar ratio = face[rho] / donor[rho];
  Scalar sum = 0;
  bool limited = false;
  for (unsigned s = 0; s < count; ++s) {
    const Scalar base = donor[s] * ratio;
    const Scalar delta = face[s] - base;
    const Scalar magnitude = delta < 0 ? -delta : delta;
    const Scalar band = 0.25 * base;
    if (magnitude > band) {
      // At the join the derivative is one. The asymptote is 2*band.
      const Scalar change = band * (2 - band / magnitude);
      face[s] = delta < 0 ? base - change : base + change;
      limited = true;
    }
    sum += face[s];
  }
  if (!(sum > 0)) return SpeciesFace::Invalid;
  if (sum != face[rho]) {
    const Scalar scale = face[rho] / sum;
    for (unsigned s = 0; s < count; ++s) face[s] *= scale;
  }
  return limited ? SpeciesFace::Limited : SpeciesFace::Unchanged;
}

// Keep the original AIR-5 interface available to downstream tests and users.
template <class Scalar>
#ifdef __CUDACC__
__host__ __device__
#endif
inline SpeciesFace LimitAir5(const Scalar* donor, Scalar* face, unsigned rho) {
  return LimitSpecies(donor, face, rho, 5);
}

}  // namespace su2nemo
