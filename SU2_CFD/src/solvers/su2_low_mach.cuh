/*!
 * \file su2_low_mach.cuh
 * \brief Compressible low-Mach corrections and Roe dissipation sensors.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#pragma once

/*--- CEulerSolver::LowMachPrimitiveCorrection. Pressure and density are
 * reconstructed independently. Keep both fixed while blending velocities. ---*/
template <int D>
__device__ inline void correctLowMach(const Options& o, State<D>& a, State<D>& b) {
  auto mach = [&](const State<D>& s) {
    double speed2 = 0;
    for (int d = 0; d < D; ++d) speed2 += s.vel[d] * s.vel[d];
    return sqrt(speed2) / sqrt(o.gamma * s.p / s.rho);
  };
  const double z = fmin(1.0, fmax(mach(a), mach(b)));
  double speedA = 0, speedB = 0;
  for (int d = 0; d < D; ++d) {
    const double mean = 0.5 * (a.vel[d] + b.vel[d]);
    const double jump = 0.5 * z * (a.vel[d] - b.vel[d]);
    a.vel[d] = mean + jump;
    b.vel[d] = mean - jump;
    speedA += a.vel[d] * a.vel[d];
    speedB += b.vel[d] * b.vel[d];
  }
  auto enthalpy = [&](const State<D>& s, double speed2) {
    return s.p / ((o.gamma - 1.0) * s.rho) + s.p / s.rho + 0.5 * speed2;
  };
  a.h = enthalpy(a, speedA);
  b.h = enthalpy(b, speedB);
}

/*--- CEulerSolver::SetPreconditioner adds a rank-one correction to the
 * pseudo-time block. Physical time derivatives and FGMRES stay unchanged. ---*/
template <int D>
__device__ inline void addPseudoTime(const Options& o, const State<D>& s, double delta, double* block) {
  constexpr int N = D + 2;
  if (!o.lowMachPreconditioner) {
    for (int k = 0; k < N; ++k) block[k * N + k] += delta;
    return;
  }
  double speed2 = 0, column[N], row[N];
  for (int d = 0; d < D; ++d) {
    speed2 += s.vel[d] * s.vel[d];
    column[d + 1] = s.vel[d];
    row[d + 1] = -s.vel[d];
  }
  column[0] = row[N - 1] = 1.0;
  column[N - 1] = s.h;
  row[0] = 0.5 * speed2;
  const double a2 = s.a * s.a;
  const double beta = fmin(1.0, fmax(fmax(speed2 / a2, 1e-10), o.betaMax * o.mach * o.mach));
  const double correction = (beta - 1.0) * ((o.gamma - 1.0) / a2);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      block[r * N + c] += delta * ((r == c ? 1.0 : 0.0) + correction * (column[r] * row[c]));
}

/*--- The first halo layer has complete gradients. Only the neighborhood
 * maximum needs a separate halo exchange for the two Ducros options. ---*/
template <bool Output, int D>
__global__ void roeSensors(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (Output ? o.points : o.stencil)) return;
  const auto* g = v.grad + i * (D + 1 + o.scalars + o.reconVars) * D;
  const bool fd = o.dissipation == RoeDissipation::FD || o.dissipation == RoeDissipation::FDDucros;
  double grad2 = 0, strain2 = 0, omega2 = 0, div = 0;
  for (int d = 0; d < D; ++d) {
    const double diag = g[d * D + d];
    div += diag;
    strain2 += 2 * diag * diag;
    grad2 += diag * diag;
    for (int k = 0; k < d; ++k) {
      const double a = g[d * D + k], b = g[k * D + d];
      grad2 += a * a + b * b;
      strain2 += (a + b) * (a + b);
      omega2 += (a - b) * (a - b);
    }
  }
  const double omega = sqrt(omega2);
  const double rho = v.state[i].rho;
  const double nu = laminarViscosity(o, v.state[i]) / rho + ((o.sa || o.sst) ? v.eddy[i] / rho : 0.0);
  if (fd) {
    const double d = v.distance[i];
    const double scale = fmax(sqrt(grad2), 1e-10) * (0.41 * 0.41) * (d * d);
    const double x = scale > 0 ? 8.0 * nu / scale : 0.0;
    // At zero distance the wall is fully shielded (standard Roe).
    v.dissipation[i] = scale > 0 ? 1.0 - tanh(x * x * x) : 0.0;
  } else {
    const double mean = 0.5 * (strain2 + omega2);
    const double b = 2.0 * omega * fmax(sqrt(strain2), omega) / fmax(mean, 1e-20);
    const double gate = tanh((b * b) * (b * b));
    const double rate = fmax(sqrt(mean), 0.1 * o.invTimeScale);
    const double length = sqrt(nu / (0.027 * rate));
    const double x = gate > 0 ? fmax(0.0, (o.desConstant * v.maxLength[i] / length) / gate - 0.5) : 0.0;
    v.dissipation[i] = gate > 0 ? tanh(x * x * x) : 1.0;
  }
  if (!Output && v.ducros) {
    if (fd) {
      double speed2 = 0;
      for (int d = 0; d < D; ++d) speed2 += v.state[i].vel[d] * v.state[i].vel[d];
      v.ducros[i] = SU2Numerics::FDCompression(div, omega, speed2, v.maxLength[i]);
    } else {
      v.ducros[i] = div * div / (div * div + omega2 + 1e-20);
    }
  }
}

template <int D>
__global__ void ducrosMaximum(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  double value = fmax(0.0, v.ducros[i]);
  for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
    const int idx = v.incident[a];
    const auto& e = v.edges[abs(idx) - 1];
    value = fmax(value, v.ducros[idx > 0 ? e.right : e.left]);
  }
  v.sensor[i] = value;
}

template <int D>
__device__ inline double roeWeight(const Options& o, const View<D>& v, const Edge& e) {
  if (!v.dissipation) return 1.0;
  const double avg = 0.5 * (v.dissipation[e.left] + v.dissipation[e.right]);
  const double sensor = v.ducros ? 0.5 * (v.sensor[e.left] + v.sensor[e.right]) : 0.0;
  if (o.dissipation == RoeDissipation::FD || o.dissipation == RoeDissipation::FDDucros)
    return sensor > 0.65 ? 1.0 : fmax(0.05, 1.0 - avg);
  return fmax(0.05, sensor + avg - sensor * avg);
}
