/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once
#include "../../../SU2_CFD/src/solvers/nemo_device.hpp"

namespace su2gpu::nemo::test {
struct Point {
  double u[maxSpecies + 5], v[maxSpecies + 11], eve[maxSpecies], ws[maxSpecies], omega;
  Transport transport;
  bool valid;
};
void Evaluate(const Gas& table, bool frozen, int count, Point* points,
              double* jacobian = nullptr, double vtLimit = -1.);

// Exact, shared stencils to disentangle limiter roundoff from differences
// in previous time steps or in the thermochemical inversion.
struct LimiterStencil {
  static constexpr unsigned n = 37, m = n * 3, p = 5 + 8 + 3;
  Edge edges[m];
  size_t offsets[n + 1];
  int neighbors[2 * m], periodic[n];
  double x[3*n], v[p*n], grad[3*p*n], range[2*p], distance[n], bounds[2*p*n];
  double component[p*n], minimum[n], edge[m];
};
void EvaluateLimiter(const Options& opts, LimiterStencil& sample);

struct DiffusionResult {
  double flux[6], densityY, speciesY, temperatureBlock;
};
DiffusionResult EvaluateDiffusion(Gradient method, bool direct, bool corrected);
}  // namespace su2gpu::nemo::test
