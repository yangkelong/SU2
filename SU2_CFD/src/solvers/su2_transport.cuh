/*!
 * \file su2_transport.cuh
 * \brief Artificial-compressibility, viscous and scalar finite-volume operators.
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#pragma once

/*--- Included after the device mesh view in CEulerGPU.cu. ---*/
template <int D>
__global__ void betaMaximum(Options o, View<D> v) {
  __shared__ double peak[128];
  const unsigned t = threadIdx.x;
  double maximum = 1e-10;
  for (size_t i = t; i < o.points; i += blockDim.x) {
    double speed = 0;
    for (int d = 0; d < D; ++d) speed += v.state[i].vel[d] * v.state[i].vel[d];
    maximum = fmax(maximum, speed);
  }
  peak[t] = maximum;
  for (unsigned stride = 64; stride; stride /= 2) {
    __syncthreads();
    if (t < stride) peak[t] = fmax(peak[t], peak[t + stride]);
  }
  if (!t) *v.beta = sqrt(o.betaFactor * peak[0]);
}

/*--- CUpwFDS_Flow for constant density, with the energy row disabled. ---*/
template <int D>
__device__ double fds(const State<D>& l, const State<D>& r, const double* n, double beta, double* f) {
  double area2 = 0, vl = 0, vr = 0, unit[D];
  for (int d = 0; d < D; ++d) {
    area2 += n[d] * n[d];
    vl += l.vel[d] * n[d];
    vr += r.vel[d] * n[d];
  }
  const double area = sqrt(area2), rho = l.rho, vn = 0.5 * (vl + vr);
  const double plus = fabs(vn + beta * area), minus = fabs(vn - beta * area);
  const double a = 0.5 * (plus + minus), b = 0.5 * (plus - minus), c = fabs(vn);
  double jump = 0;
  for (int d = 0; d < D; ++d) {
    unit[d] = area > 0 ? n[d] / area : 0;
    jump += unit[d] * (r.vel[d] - l.vel[d]);
  }
  const double dp = r.p - l.p;
  const double mass = (a * dp + b * beta * rho * jump) / (beta * beta);
  f[0] = rho * vn - 0.5 * mass;
  for (int d = 0; d < D; ++d) {
    const double u = unit[d], dv = r.vel[d] - l.vel[d];
    const double diss = b * u * dp / beta + rho * ((a - c) * u * jump + c * (2 - u * u) * dv);
    f[d + 1] = 0.5 * (rho * (l.vel[d] * vl + r.vel[d] * vr) + (l.p + r.p) * n[d]
                      - diss - 0.5 * (l.vel[d] + r.vel[d]) * mass);
  }
  f[D + 1] = 0;
  return c + beta * area;
}

template <int D>
__device__ double property(Options o, View<D> v, size_t i, int k) {
  const auto& s = v.state[i];
  if (k < D) return s.vel[k];
  if (k == D) return s.p / (o.gas * s.rho);
  const int pressure = D + 1 + o.scalars;
  if (k == pressure) return s.p;
  if (k == pressure + 1) return s.rho;
  if (k == pressure + 2) return s.h;
  return v.scalar[i * o.scalars + k - D - 1];
}

/*--- Signed dual-face Green-Gauss gradient. Boundary normals point inward. ---*/
template <int D>
__global__ void gradients(Options o, View<D> v, int active) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const int width = D + 1 + o.scalars + o.reconVars;
  for (int k = 0; k < active; ++k) {
    const double here = property(o, v, i, k);
    double grad[D]{};
    for (unsigned j = v.row[i]; j < v.row[i + 1]; ++j) {
      const int idx = v.incident[j];
      const auto& e = v.edges[abs(idx) - 1];
      const double mean = (idx > 0 ? 0.5 : -0.5) * (here + property(o, v, idx > 0 ? e.right : e.left, k));
      for (int d = 0; d < D; ++d) grad[d] += mean * e.normal[d];
    }
    for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
      if (v.faces[j].kind == Boundary::Periodic) continue;
      for (int d = 0; d < D; ++d) grad[d] -= here * v.faces[j].normal[d];
    }
    for (int d = 0; d < D; ++d) v.grad[(i * width + k) * D + d] = grad[d] / v.fullVolume[i];
  }
}

template <int D>
__global__ void correctWallGradients(Options o, View<D> v, int active) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.stencil) return;
  const int width = D + 1 + o.scalars + o.reconVars;
  /*--- Slip and symmetry planes retain the normal derivative of normal
   * velocity, and remove mixed normal/tangent velocity derivatives. ---*/
  auto* g = v.grad + i * width * D;
  for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a) {
    if (v.faces[a].kind != Boundary::Slip) continue;
    const auto* n = v.faces[a].unit;
    double gn[D]{}, ng[D]{}, ngn = 0;
    for (int k = 0; k < D; ++k) {
      for (int d = 0; d < D; ++d) {
        gn[k] += g[k * D + d] * n[d];
        ng[d] += n[k] * g[k * D + d];
      }
    }
    for (int d = 0; d < D; ++d) ngn += ng[d] * n[d];
    for (int k = 0; k < D; ++k)
      for (int d = 0; d < D; ++d)
        g[k * D + d] += (2 * n[k] * ngn - gn[k]) * n[d] - n[k] * ng[d];
    for (int k = D; k < active; ++k) {
      double dot = 0;
      for (int d = 0; d < D; ++d) dot += g[k * D + d] * n[d];
      for (int d = 0; d < D; ++d) g[k * D + d] -= dot * n[d];
    }
  }
}

template <int D>
__device__ void corrected(Options o, View<D> v, size_t i, size_t j, int k, double* g) {
  const unsigned width = D + 1 + o.scalars + o.reconVars;
  const auto* gi = v.grad + (i * width + k) * D;
  const auto* gj = v.grad + (j * width + k) * D;
  double dx[D], norm = 0, prod = 0;
  for (int d = 0; d < D; ++d) {
    dx[d] = v.coord[j * D + d] - v.coord[i * D + d];
    norm += dx[d] * dx[d];
    g[d] = 0.5 * (gi[d] + gj[d]);
    prod += g[d] * dx[d];
  }
  if (norm > 0) {
    const double delta = (property(o, v, j, k) - property(o, v, i, k) - prod) / norm;
    for (int d = 0; d < D; ++d) g[d] += delta * dx[d];
  }
}

template <int D>
__device__ void stress(const double* grad, const double* n, double mu, double* force) {
  double div = 0;
  for (int d = 0; d < D; ++d) div += grad[d * D + d];
  for (int d = 0; d < D; ++d) {
    double t = -(2.0 / 3.0) * div * n[d];
    for (int k = 0; k < D; ++k) t += (grad[d * D + k] + grad[k * D + d]) * n[k];
    force[d] = mu * t;
  }
}

template <int D>
__device__ double diffusionRadius(Options o, View<D> v, size_t i, size_t j, const double* n) {
  double area2 = 0;
  for (int d = 0; d < D; ++d) area2 += n[d] * n[d];
  const double eddy = v.eddy ? 0.5 * (v.eddy[i] + v.eddy[j]) : 0.0;
  const double mu = 0.5 * (laminarViscosity(o, v.state[i]) + laminarViscosity(o, v.state[j]));
  const double effective = (4.0 / 3.0) * (mu + eddy) + o.gamma * (mu / o.pr + eddy / o.prt);
  return 2 * area2 * effective / (v.state[i].rho + v.state[j].rho);
}

template <int D>
__device__ void viscousFlux(Options o, View<D> v, size_t i, size_t j, const State<D>& other,
                            const double* n, double* f, double* left, double* right, double distance = 0,
                            bool fullBoundaryCp = false) {
  double grad[(D + 1) * D], force[D];
  for (int k = 0; k <= D; ++k) corrected(o, v, i, j, k, grad + k * D);
  const double eddy = v.eddy ? 0.5 * (v.eddy[i] + v.eddy[j]) : 0.0;
  const double mu = 0.5 * (laminarViscosity(o, v.state[i]) + laminarViscosity(o, v.state[j]));
  stress<D>(grad, n, mu + eddy, force);
  /*--- SU2's far-field ghost copies both viscosities but leaves Cp and
   * conductivity zero. Supersonic outlets copy the complete interior state.
   * Boundary gradients are not skewness-corrected. ---*/
  const double heat = (i == j && !fullBoundaryCp ? 0.5 : 1.0) * o.gamma / (o.gamma - 1) * o.gas *
                      (mu / o.pr + eddy / o.prt);
  for (int d = 0; d < D; ++d) {
    f[d + 1] -= force[d];
    f[D + 1] -= 0.5 * (v.state[i].vel[d] + other.vel[d]) * force[d] + heat * grad[D * D + d] * n[d];
  }
  if (!left) return;

  /*--- Thin-layer Jacobian with frozen transport coefficients. On a far-field
   * face the reflected point sets the distance, and only the left block enters
   * the matrix. The Cp ratio in the boundary Jacobian uses full conductivity. ---*/
  constexpr int N = D + 2, E = (N - 1) * N;
  double area2 = 0, speed2 = 0, u[D], dist2 = 0;
  for (int d = 0; d < D; ++d) {
    const double dx = v.coord[i * D + d] - v.coord[j * D + d];
    dist2 += dx * dx;
    area2 += n[d] * n[d];
    u[d] = 0.5 * (v.state[i].vel[d] + other.vel[d]);
    speed2 += u[d] * u[d];
  }
  if (i != j) distance = sqrt(dist2);
  if (!(distance > 0 && area2 > 0)) return;
  const double rho = 0.5 * (v.state[i].rho + other.rho), p = 0.5 * (v.state[i].p + other.p);
  const double scale = sqrt(area2) / distance, xi = scale * (mu + eddy) / rho;
  const double cond = scale * o.gamma / (o.gamma - 1) * (mu / o.pr + eddy / o.prt);
  const double phi = (o.gamma - 1) / rho;
  double energy = cond * (0.5 * phi * speed2 - p / (rho * rho)), work = 0;
  for (int d = 0; d < D; ++d) {
    const int row = (d + 1) * N;
    double drho = 0;
    for (int k = 0; k < D; ++k) {
      const double entry = xi * ((k == d) + n[d] * n[k] / (3 * area2));
      left[row + k + 1] += entry;
      if (right) right[row + k + 1] -= entry;
      drho += entry * u[k];
    }
    left[row] -= drho;
    if (right) right[row] += drho;
    energy -= drho * u[d];
    work += 0.5 * force[d] * u[d] / rho;
    const double momentum = drho - cond * phi * u[d];
    left[E + d + 1] += momentum - 0.5 * force[d] / rho;
    if (right) right[E + d + 1] -= momentum + 0.5 * force[d] / rho;
  }
  left[E] += energy + work;
  left[E + N - 1] += cond * phi;
  if (right) {
    right[E] += work - energy;
    right[E + N - 1] -= cond * phi;
  }
}

template <int D>
__global__ void speciesResidual(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  const double ri = v.state[i].rho;
  for (unsigned k = 0; k < o.scalars; ++k) {
    const auto index = i * o.scalars + k;
    const double yi = v.scalar[index];
    double sum = 0;
    for (unsigned a = v.row[i]; a < v.row[i + 1]; ++a) {
      const int idx = v.incident[a];
      const auto& e = v.edges[abs(idx) - 1];
      const size_t j = idx > 0 ? e.right : e.left;
      const double rj = v.state[j].rho, yj = v.scalar[j * o.scalars + k];
      double grad[D], q = 0, proj = 0;
      corrected(o, v, i, j, D + 1 + k, grad);
      for (int d = 0; d < D; ++d) {
        const double normal = idx > 0 ? e.normal[d] : -e.normal[d];
        q += 0.5 * (v.state[i].vel[d] + v.state[j].vel[d]) * normal;
        proj += grad[d] * normal;
      }
      sum += q * (q >= 0 ? yi * ri : yj * rj) - 0.5 * (ri + rj) * o.diffusion * proj;
    }
    for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
      const auto& face = v.faces[j];
      if (face.wall) continue;
      const auto& far = v.far[j];
      double q = 0;
      for (int d = 0; d < D; ++d) q -= 0.5 * (v.state[i].vel[d] + far.vel[d]) * face.normal[d];
      sum += q * (q >= 0 ? yi * ri : o.scalarInf[k] * far.rho);
    }
    v.scalarRes[index] = sum;
  }
}

template <int D>
__global__ void speciesUpdate(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  const double rho = v.state[i].rho;
  for (unsigned k = 0; k < o.scalars; ++k) {
    const size_t index = i * o.scalars + k;
    double& value = v.scalar[index];
    const double du = -o.scalarCfl * v.dt[i] / v.volume[i] * v.scalarRes[index];
    value = (rho * value + du) / rho;
    if (!isfinite(value)) atomicExch(&v.report->failed, 1);
  }
}

template <int D>
__global__ void scalarStats(Options o, View<D> v) {
  __shared__ double sum[128], peak[128];
  __shared__ unsigned id[128];
  const unsigned t = threadIdx.x, k = blockIdx.x;
  double norm = 0, maximum = 0;
  unsigned location = o.overset ? ~0u : 0;
  for (size_t i = t; i < o.points; i += blockDim.x) {
    if (v.overset && v.overset[i]) continue;
    const double r = fabs(v.scalarRes[i * o.scalars + k]);
    norm += r * r;
    if (r > maximum || location == ~0u) {
      maximum = r;
      location = i;
    }
  }
  sum[t] = norm;
  peak[t] = maximum;
  id[t] = location;
  for (unsigned stride = 64; stride; stride /= 2) {
    __syncthreads();
    if (t < stride) {
      sum[t] += sum[t + stride];
      if (peak[t + stride] > peak[t] ||
          (o.overset && peak[t + stride] == peak[t] && id[t + stride] < id[t])) {
        peak[t] = peak[t + stride];
        id[t] = id[t + stride];
      }
    }
  }
  if (!t) {
    if (o.steps && !k) {
      v.stats->linearSteps = v.krylov->iterations;
      v.stats->cflLinearResidual = v.krylov->relative;
      v.stats->linearResidual = o.checkLinearResidual && !o.amgxTurb ? v.krylov->checkedRelative : v.krylov->relative;
      if (v.krylov->failed || !isfinite(v.krylov->relative)) atomicExch(&v.report->failed, 1);
    }
    if (!isfinite(sum[0])) atomicExch(&v.report->failed, 1);
    const auto count = o.overset ? o.solvePoints : o.points;
    const double floor = o.overset && (o.devices > 1 || o.amgx) ? 0.0 : o.epsilon * o.epsilon;
    v.stats->rms[k] = fmax(floor, count ? sqrt(sum[0] / count) : 0.0);
    v.stats->maximum[k] = fmax(floor, peak[0]);
    v.stats->location[k] = count ? id[0] : 0;
  }
}
