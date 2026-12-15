/*!
 * \file su2_sw.cuh
 * \brief Steger-Warming and modified Steger-Warming Euler fluxes.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

template <int D>
struct SWSplitState {
  double rho, vel[D], a;
};

template <int D>
__device__ inline void swEigenSystem(double rho, const double* vel, double a, const double* unit,
                                     double gamma, double* p, double* invP) {
  constexpr int N = D + 2;
  static_assert(D == 2 || D == 3);
  for (int k = 0; k < N * N; ++k) p[k] = invP[k] = 0.0;

  double vn = 0.0, vel2 = 0.0;
  for (int d = 0; d < D; ++d) {
    vn += vel[d] * unit[d];
    vel2 += vel[d] * vel[d];
  }
  vel2 *= 0.5;
  const double gm1 = gamma - 1.0;

  if constexpr (D == 2) {
    p[0] = 1.0;
    p[N] = vel[0];
    p[2 * N] = vel[1];
    p[3 * N] = vel2;
    p[N + 1] = rho * unit[1];
    p[2 * N + 1] = -rho * unit[0];
    p[3 * N + 1] = rho * (vel[0] * unit[1] - vel[1] * unit[0]);

    const double tmp = gm1 / (a * a);
    invP[0] = 1.0 - tmp * vel2;
    invP[1] = tmp * vel[0];
    invP[2] = tmp * vel[1];
    invP[3] = -tmp;
    invP[N] = (unit[0] * vel[1] - unit[1] * vel[0]) / rho;
    invP[N + 1] = unit[1] / rho;
    invP[N + 2] = -unit[0] / rho;
  } else {
    for (int d = 0; d < D; ++d) p[d] = unit[d];
    p[N] = vel[0] * unit[0];
    p[N + 1] = vel[0] * unit[1] - rho * unit[2];
    p[N + 2] = vel[0] * unit[2] + rho * unit[1];
    p[2 * N] = vel[1] * unit[0] + rho * unit[2];
    p[2 * N + 1] = vel[1] * unit[1];
    p[2 * N + 2] = vel[1] * unit[2] - rho * unit[0];
    p[3 * N] = vel[2] * unit[0] - rho * unit[1];
    p[3 * N + 1] = vel[2] * unit[1] + rho * unit[0];
    p[3 * N + 2] = vel[2] * unit[2];
    p[4 * N] = vel2 * unit[0] + rho * (vel[1] * unit[2] - vel[2] * unit[1]);
    p[4 * N + 1] = vel2 * unit[1] - rho * (vel[0] * unit[2] - vel[2] * unit[0]);
    p[4 * N + 2] = vel2 * unit[2] + rho * (vel[0] * unit[1] - vel[1] * unit[0]);

    double tmp = gm1 / (a * a) * unit[0];
    invP[0] = unit[0] - tmp * vel2 - (unit[2] * vel[1] - unit[1] * vel[2]) / rho;
    invP[1] = tmp * vel[0];
    invP[2] = tmp * vel[1] + unit[2] / rho;
    invP[3] = tmp * vel[2] - unit[1] / rho;
    invP[4] = -tmp;
    tmp = gm1 / (a * a) * unit[1];
    invP[N] = unit[1] - tmp * vel2 + (unit[2] * vel[0] - unit[0] * vel[2]) / rho;
    invP[N + 1] = tmp * vel[0] - unit[2] / rho;
    invP[N + 2] = tmp * vel[1];
    invP[N + 3] = tmp * vel[2] + unit[0] / rho;
    invP[N + 4] = -tmp;
    tmp = gm1 / (a * a) * unit[2];
    invP[2 * N] = unit[2] - tmp * vel2 - (unit[1] * vel[0] - unit[0] * vel[1]) / rho;
    invP[2 * N + 1] = tmp * vel[0] + unit[1] / rho;
    invP[2 * N + 2] = tmp * vel[1] - unit[0] / rho;
    invP[2 * N + 3] = tmp * vel[2];
    invP[2 * N + 4] = -tmp;
  }

  const double rhoOn2 = 0.5 * rho;
  const double rhoOnTwoC = rhoOn2 / a;
  p[D] = p[D + 1] = rhoOnTwoC;
  for (int d = 0; d < D; ++d) {
    p[(d + 1) * N + D] = rhoOnTwoC * vel[d] + rhoOn2 * unit[d];
    p[(d + 1) * N + D + 1] = rhoOnTwoC * vel[d] - rhoOn2 * unit[d];
  }
  p[(D + 1) * N + D] = rhoOnTwoC * vel2 + rhoOn2 * (vn + a / gm1);
  p[(D + 1) * N + D + 1] = rhoOnTwoC * vel2 - rhoOn2 * (vn - a / gm1);

  const double acoustic = gm1 / (rho * a);
  for (int k = D; k < N; ++k) {
    const double sign = k == D ? 1.0 : -1.0;
    invP[k * N] = -sign * vn / rho + acoustic * vel2;
    for (int d = 0; d < D; ++d)
      invP[k * N + d + 1] = sign * unit[d] / rho - acoustic * vel[d];
    invP[k * N + D + 1] = acoustic;
  }
}

template <int D, bool Positive>
__device__ inline void swSplitMatrix(const SWSplitState<D>& s, const double* unit, double gamma,
                                     double area, double* matrix) {
  constexpr int N = D + 2;
  double p[N * N], invP[N * N];
  swEigenSystem<D>(s.rho, s.vel, s.a, unit, gamma, p, invP);
  double vn = 0.0;
  for (int d = 0; d < D; ++d) vn += s.vel[d] * unit[d];
  for (int row = 0; row < N; ++row) {
    for (int col = 0; col < N; ++col) {
      double value = 0.0;
      for (int k = 0; k < N; ++k) {
        double lambda = k < D ? vn : (k == D ? vn + s.a : vn - s.a);
        lambda = Positive ? fmax(lambda, 0.0) : fmin(lambda, 0.0);
        value += p[row * N + k] * lambda * invP[k * N + col];
      }
      matrix[row * N + col] = area * value;
    }
  }
}

template <int D>
__global__ void mswPrepare(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const bool boundary = v.physical[i];
  const double pressure = v.state[i].p;
  double sensor = 0.0;
  for (unsigned k = v.row[i]; k < v.row[i + 1]; ++k) {
    const int idx = v.incident[k];
    const auto& edge = v.edges[abs(idx) - 1];
    const size_t j = idx > 0 ? edge.right : edge.left;
    if (boundary && !v.physical[j]) continue;
    const double neighbor = v.state[j].p;
    sensor = fmax(sensor, fabs(neighbor - pressure) / fmin(neighbor, pressure));
  }
  v.sensor[i] = sensor;
}

template <int D>
__device__ inline double mswPartialSensor(const View<D>& v, unsigned i) {
  const bool boundary = v.physical[i];
  const double pressure = v.state[i].p;
  double sensor = 0.0;
  for (unsigned k = v.row[i]; k < v.row[i + 1]; ++k) {
    const int idx = v.incident[k];
    const auto& edge = v.edges[abs(idx) - 1];
    const unsigned j = idx > 0 ? edge.right : edge.left;
    if (v.periodicNode[j] || (boundary && !v.physical[j])) continue;
    const double neighbor = v.state[j].p;
    // PERIODIC_SENSOR divides the running maximum by the local pressure scale.
    sensor = fmax(sensor, fabs(neighbor - pressure)) / fmin(neighbor, pressure);
  }
  return sensor;
}

template <int D>
__global__ void completePeriodicMsw(Options o, View<D> v, unsigned pair) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    const auto& face = v.faces[a];
    if (face.kind != Boundary::Periodic || face.pair != pair || face.neighbor <= i) continue;
    const unsigned j = face.neighbor;
    const double left = fmax(v.sensor[i], mswPartialSensor(v, j));
    const double right = fmax(v.sensor[j], mswPartialSensor(v, i));
    v.sensor[i] = left;
    v.sensor[j] = right;
  }
}

template <int D, bool Modified, bool Interior>
__device__ inline void swFlux(const State<D>& l, const State<D>& r, const double* normal, const Options& o,
                              double sensorL, double sensorR, bool fallback, double* flux, double* jacLeft,
                              double* jacRight) {
  constexpr int N = D + 2;
  static_assert(D == 2 || D == 3);
  double area2 = 0.0;
  for (int d = 0; d < D; ++d) area2 += normal[d] * normal[d];
  const double area = sqrt(area2);
  const double invArea = area > 0.0 ? 1.0 / area : 0.0;
  double unit[D];
  for (int d = 0; d < D; ++d) unit[d] = normal[d] * invArea;

  auto soundSpeed = [&](const State<D>& s) {
    double speed2 = 0.0;
    for (int d = 0; d < D; ++d) speed2 += s.vel[d] * s.vel[d];
    return sqrt(fmax((o.gamma - 1.0) * (s.h - 0.5 * speed2), o.epsilon));
  };

  double w = 0.0;
  if constexpr (Modified) {
    const double dp = fmax(sensorL, sensorR) - o.mswAlpha * 0.06;
    const double sign = dp > 0.0 ? 1.0 : -1.0;
    w = fallback && !o.lowMachCorrection ? 0.0 : 0.25 * (1.0 - sign * (1.0 - exp(-100.0 * fabs(dp))));
  }
  const double onemw = 1.0 - w;
  SWSplitState<D> left, right;
  left.rho = onemw * l.rho + w * r.rho;
  right.rho = onemw * r.rho + w * l.rho;
  if (Modified && Interior && !o.lowMachCorrection) {
    // CPU SIMD MSW averages temperatures before taking the square root.
    const double tl = l.p / l.rho, tr = r.p / r.rho;
    left.a = sqrt(o.gamma * (onemw * tl + w * tr));
    right.a = sqrt(o.gamma * (onemw * tr + w * tl));
  } else {
    // Scalar SW and open-boundary MSW use enthalpy-based sound speeds.
    const double soundL = soundSpeed(l), soundR = soundSpeed(r);
    left.a = onemw * soundL + w * soundR;
    right.a = onemw * soundR + w * soundL;
  }
  for (int d = 0; d < D; ++d) {
    left.vel[d] = onemw * l.vel[d] + w * r.vel[d];
    right.vel[d] = onemw * r.vel[d] + w * l.vel[d];
  }

  double conservativeL[N], conservativeR[N], split[N * N];
  conservativeL[0] = l.rho;
  conservativeR[0] = r.rho;
  for (int d = 0; d < D; ++d) {
    conservativeL[d + 1] = l.rho * l.vel[d];
    conservativeR[d + 1] = r.rho * r.vel[d];
  }
  conservativeL[N - 1] = l.rho * l.h - l.p;
  conservativeR[N - 1] = r.rho * r.h - r.p;

  double* matrix = jacLeft ? jacLeft : split;
  swSplitMatrix<D, true>(left, unit, o.gamma, area, matrix);
  for (int row = 0; row < N; ++row) {
    double value = 0.0;
    for (int col = 0; col < N; ++col) value += matrix[row * N + col] * conservativeL[col];
    flux[row] = value;
  }

  matrix = jacRight ? jacRight : split;
  swSplitMatrix<D, false>(right, unit, o.gamma, area, matrix);
  for (int row = 0; row < N; ++row) {
    double value = 0.0;
    for (int col = 0; col < N; ++col) value += matrix[row * N + col] * conservativeR[col];
    flux[row] += value;
  }
}
