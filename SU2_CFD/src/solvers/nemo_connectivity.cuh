/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

constexpr unsigned threads = 128;

template <unsigned dim>
__device__ inline double Area(const double* normal) {
  double norm2 = 0;
  for (unsigned d = 0; d < dim; ++d) norm2 += normal[d] * normal[d];
  return sqrt(norm2);
}

struct Connectivity {
  const size_t* offsets;
  const int* incidence;
  const int* neighbors;
  const size_t* boundaryOffsets;
  const Boundary* boundaries;
  const Exterior* exterior;
  double *boundaryFlux, *boundaryJac;
  const double *xyz, *grad, *axisGrad;
  const Transport* z;
  double *viscFlux, *viscBoundaryFlux, *viscBoundaryJac;
  const double* degree;
  __device__ unsigned Degree(unsigned i) const {
    return degree ? unsigned(degree[i]) : unsigned(offsets[i + 1] - offsets[i]);
  }
};
