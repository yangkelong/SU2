/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// CFVMFlowSolverBase::ComputeAxisymmetricAuxGradients. For NEMO the three
// auxiliary fields are zero on the symmetry axis.
__global__ void AxisFields(size_t count, int ns, Connectivity mesh, const double* prim, double* aux) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const double y = mesh.xyz[2 * i + 1];
  const auto* v = prim + i * (ns + 10);
  const double q = y > 1.e-16 ? mesh.z[i].mu * v[ns + 3] / y : 0.;
  aux[3 * i] = q;
  aux[3 * i + 1] = q * v[ns + 3];
  aux[3 * i + 2] = q * v[ns + 2];
}

__device__ __noinline__ void AxisSource(size_t i, const Gas& gas, Options opt, Connectivity mesh, double vol,
                                     const double* u, const double* v, const double* ev, double* r) {
  const int ns = gas.ns, en = ns + 2, nv = en + 2;
  const double y = mesh.xyz[2 * i + 1], inv = y != 0. ? 1. / y : 0.;
  const double rho = v[nv + 1], rv = u[ns + 1];
  for (int s = 0; s < ns; ++s) r[s] += inv * rv * (v[s] / rho) * vol;
  r[ns] += inv * rv * u[ns] / rho * vol;
  r[ns + 1] += inv * rv * rv / rho * vol;
  r[en] += inv * rv * v[nv + 2] * vol;
  r[en + 1] += inv * rv * u[en + 1] / rho * vol;
  if (!opt.viscous) return;
  const auto& z = mesh.z[i];
  const auto* grad = mesh.grad + 2 * i * (nv + 6);
  const auto* aux = mesh.axisGrad + 6 * i;
  double sum = 0., jh = 0., jv = 0.;
  for (int s = 0; s < opt.heavy; ++s) sum += rho * z.diff[s] * grad[2 * s + 1];
  for (int s = 0; s < opt.heavy; ++s) {
    const double f = rho * z.diff[s] * grad[2 * s + 1] - v[s] * sum;
    jh += f * SpeciesH(gas, s, v[ns], ev[s]);
    jv += f * ev[s];
  }
  constexpr double twoThirds = 2. / 3.;
  const auto* g = grad + 2 * (ns + 2);
  const double vx = v[ns + 2], vy = v[ns + 3];
  const double q = (z.ktr + z.kve) * grad[2 * ns + 1], qv = z.kve * grad[2 * ns + 3];
  r[ns] -= vol * (inv * z.mu * (g[1] + g[2]) - twoThirds * aux[0]);
  r[ns + 1] -= vol * (inv * z.mu * 2 * (g[3] - vy * inv) - twoThirds * aux[1]);
  r[en] -= vol * (inv * (jh + z.mu * (vx * (g[2] + g[1]) +
                       vy * twoThirds * (2 * g[3] - g[0] - vy * inv)) + q) - twoThirds * (aux[3] + aux[4]));
  r[en + 1] -= vol * (inv * (jv + qv));
}

__device__ inline void AxisJacobian(int ns, double y, double vol, const double* u, const double* v,
                                    const double* dp, double* jac) {
  if (y == 0.) return;
  const int en = ns + 2, nv = en + 2;
  const double rho = v[nv + 1], vy = u[ns + 1] / rho, scale = (1 / y) * vol;
  for (int i = 0; i < nv; ++i) {
    const double phi = i < ns ? v[i] / rho : i == en ? v[nv + 2] : u[i] / rho;
    for (int j = 0; j < nv; ++j) {
      const double dv = j < ns ? -vy : j == ns + 1 ? 1. : 0.;
      jac[i * nv + j] += scale * (phi * dv + (i == j ? vy : 0.) + (i == en ? dp[j] * vy : 0.));
    }
  }
}
