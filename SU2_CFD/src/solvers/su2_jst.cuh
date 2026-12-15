/*!
 * \file su2_jst.cuh
 * \brief Scalar-dissipation JST operators for the resident compressible solver.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/*--- Included after the device mesh view in CEulerGPU.cu. ---*/
template <int D, bool KE>
__global__ void jstPrepare(Options o, View<D> v) {
  constexpr int N = D + 2;
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const auto& here = v.state[i];
  const double* ui = v.solution + i * N;
  const bool boundary = v.physical[i];
  double numerator = 0.0, denominator = 0.0, lambda = 0.0, laplacian[N]{};
  for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
    const int idx = v.incident[a];
    const auto& edge = v.edges[abs(idx) - 1];
    const size_t j = idx > 0 ? edge.right : edge.left;
    const auto& there = v.state[j];
    lambda += spectralRadius(here, there, edge.normal);
    if (boundary && !v.physical[j]) continue;
    numerator += there.p - here.p;
    denominator += there.p + here.p;
    if constexpr (!KE) {
      const double* uj = v.solution + j * N;
      for (int k = 0; k < N; ++k) laplacian[k] += uj[k] - ui[k];
      laplacian[N - 1] += there.p - here.p;
    }
  }
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (face.kind == Boundary::Periodic || (face.wall && !face.noSlip)) continue;
    lambda += spectralRadius(here, here, face.normal);
  }
  v.sensor[i] = denominator > 0.0 ? fabs(numerator) / denominator : 0.0;
  v.lambda[i] = lambda;
  if constexpr (!KE)
    for (int k = 0; k < N; ++k) v.laplacian[i * N + k] = laplacian[k];
}

template <int D>
__device__ inline void jstDissipationJacobian(const State<D>& state, double gamma, double coefficient,
                                              double* jac) {
  constexpr int N = D + 2;
  for (int k = 0; k < N - 1; ++k) jac[k * N + k] += coefficient;
  jac[(N - 1) * N + N - 1] += coefficient * gamma;
  coefficient *= gamma - 1.0;
  double* energy = jac + (N - 1) * N;
  for (int d = 0; d < D; ++d) {
    energy[d + 1] -= coefficient * state.vel[d];
    energy[0] += coefficient * state.vel[d] * state.vel[d];
  }
}

/*--- The normal points from i to j and includes the face area. The returned
 * Jacobians are derivatives with respect to the two conservative states. ---*/
template <int D, bool KE>
__device__ inline void jst(const Options& o, const View<D>& v, unsigned i, unsigned j, const double* normal,
                           double* flux, double* jacLeft, double* jacRight) {
  constexpr int N = D + 2;
  static_assert(D == 2 || D == 3);
  const auto& left = v.state[i];
  const auto& right = v.state[j];
  State<D> avg;
  avg.rho = 0.5 * (left.rho + right.rho);
  avg.p = 0.5 * (left.p + right.p);
  avg.h = 0.5 * (left.h + right.h);
  avg.a = 0.5 * (left.a + right.a);
  double area2 = 0.0, projVel = 0.0, mass = 0.0, difference[N];
  difference[0] = left.rho - right.rho;
  for (int d = 0; d < D; ++d) {
    avg.vel[d] = 0.5 * (left.vel[d] + right.vel[d]);
    area2 += normal[d] * normal[d];
    projVel += avg.vel[d] * normal[d];
    difference[d + 1] = left.rho * left.vel[d] - right.rho * right.vel[d];
    mass += avg.rho * avg.vel[d] * normal[d];
  }
  difference[N - 1] = left.rho * left.h - right.rho * right.h;
  flux[0] = mass;
  for (int d = 0; d < D; ++d) flux[d + 1] = mass * avg.vel[d] + normal[d] * avg.p;
  flux[N - 1] = mass * avg.h;

  const double avgLambda = fabs(projVel) + avg.a * sqrt(area2);
  const double phiLeft = pow(0.25 * v.lambda[i] / avgLambda, o.jstStretch);
  const double phiRight = pow(0.25 * v.lambda[j] / avgLambda, o.jstStretch);
  const double lambda = 4.0 * phiLeft * phiRight / (phiLeft + phiRight) * avgLambda;
  const double ni = v.row[i + 1] - v.row[i], nj = v.row[j + 1] - v.row[j];
  const double sc2 = 3.0 * (ni + nj) / (ni * nj);
  const double eps2 = o.jst2 * 0.5 * (v.sensor[i] + v.sensor[j]) * sc2;
  const double eps4 = KE ? 0.0 : fmax(0.0, o.jst4 - eps2) * 0.25 * sc2 * sc2;
  for (int k = 0; k < N; ++k) {
    const double fourth = KE ? 0.0 : v.laplacian[i * N + k] - v.laplacian[j * N + k];
    flux[k] += (eps2 * difference[k] - eps4 * fourth) * lambda;
  }
  if (!jacLeft) return;
  inviscidJacobian(left, normal, o.gamma, 0.5, jacLeft);
  inviscidJacobian(right, normal, o.gamma, 0.5, jacRight);
  const double dissipLeft = o.jstFix * (eps2 + eps4 * (ni + 1.0)) * lambda;
  const double dissipRight = -o.jstFix * (eps2 + eps4 * (nj + 1.0)) * lambda;
  jstDissipationJacobian(left, o.gamma, dissipLeft, jacLeft);
  jstDissipationJacobian(right, o.gamma, dissipRight, jacRight);
}
