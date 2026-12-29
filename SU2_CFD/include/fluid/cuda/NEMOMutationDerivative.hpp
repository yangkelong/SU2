/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Shared finite-difference stencil for the CPU library and CUDA RRHO table.
// No dependency on the CUDA runtime or on Mutation++ headers.
#ifdef __CUDACC__
#define SU2_MPP_DIFF_FN __host__ __device__
#else
#define SU2_MPP_DIFF_FN
#endif

namespace su2gpu::nemo::rrho {

struct Difference {
  double x, h;
  int direction;

  // Scale partial densities by the total molar concentration times the
  // species molar mass. This gives a nonzero perturbation at zero density
  // without perturbing electrons on the mass scale of heavy particles.
  SU2_MPP_DIFF_FN Difference(double state, double scale, bool temperature)
      : x(state), h(6.055454452393343e-6 * scale), direction(0) {  // cbrt(DBL_EPSILON)
    if (x - h < (temperature ? 50. : 0.)) direction = 1;
    else if (temperature && x + h > 80000.) direction = -1;
  }

  SU2_MPP_DIFF_FN bool usesBase() const { return direction != 0; }

  // The first and second samples are (+h, -h) or two steps into the domain.
  SU2_MPP_DIFF_FN double point(int sample) const {
    return x + h * (usesBase() ? direction * sample : (sample == 1 ? 1 : -1));
  }

  SU2_MPP_DIFF_FN double slope(double base, double f1, double f2) const {
    if (usesBase()) return direction * (4. * (f1 - base) - (f2 - base)) / (2. * h);
    return (f1 - f2) / (2. * h);
  }
};

}  // namespace su2gpu::nemo::rrho

#undef SU2_MPP_DIFF_FN
