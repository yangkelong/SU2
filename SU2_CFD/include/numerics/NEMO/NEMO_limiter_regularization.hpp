/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

namespace su2nemo {

/* Dimensioned SI primitives can vary by orders of magnitude, e.g. enthalpy
 * near 1e7 J/kg. In almost flat directions a few ulps of subtraction error
 * can dominate the ratio of two small slopes. Use the second-order difference
 * scale h = cbrt(epsilon), balancing h^2 with epsilon/h. Smoothly approach
 * the constant-state factor 1 only if BOTH one-sided differences are small.
 * The original coefficient is retained exactly outside the transition.
 * For a velocity near zero use at least the local acoustic speed as scale.
 */
template <class Scalar>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Scalar RegularizeSlope(Scalar phi, Scalar delta, Scalar projection, Scalar value, Scalar sound, bool velocity) {
  constexpr double relativeWidth = 6.055454452393343e-6;  // cbrt(2^-52)
  const Scalar magnitude = value < 0 ? -value : value;
  const Scalar scale = velocity && magnitude < sound ? sound : magnitude;
  const Scalar width = relativeWidth * scale;
  const Scalar d = delta < 0 ? -delta : delta;
  const Scalar p = projection < 0 ? -projection : projection;
  const Scalar variation = d > p ? d : p;
  if (variation >= width) return phi;
  const Scalar x = variation / width;
  return 1. + (phi - 1.) * (x * x * (3. - 2. * x));
}

}  // namespace su2nemo
