/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Mirror CLimiterDetails, including the signed cubic term of Nishikawa R4.
template <class Kind>
__device__ inline double limiterValue(Kind kind, double proj, double delta, double eps) {
  if (kind == Kind::R3 || kind == Kind::R4 || kind == Kind::R5) {
    const double p = fabs(delta), m = fabs(proj);
    if (p > 2.0 * m) return 1.0;
    double power = p * p, weight = 4.0 * m * m;
    if (kind == Kind::R4) {
      power *= delta;
      weight = 2.0 * m * (p * p - 2.0 * m * (p - 2.0 * m));
    } else if (kind == Kind::R5) {
      power *= power;
      weight *= 2.0 * (p * p - 2.0 * m * (p - m));
    }
    const double y = p * fabs(power) + eps;
    return (y + p * weight) / (y + m * (power + weight));
  }
  const double y = delta * (delta + proj) + eps;
  return (y + delta * proj) / (y + 2.0 * proj * proj);
}
