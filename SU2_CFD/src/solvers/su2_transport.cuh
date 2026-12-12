/*!
 * \file su2_transport.cuh
 * \brief Explicit artificial-compressibility, viscous and scalar finite-volume operators.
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
  return v.scalar[i * o.scalars + k - D - 1];
}

/*--- Signed dual-face Green-Gauss gradient. Boundary normals point inward. ---*/
template <int D>
__global__ void gradients(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  const int width = D + 1 + o.scalars;
  for (int k = 0; k < width; ++k) {
    const double here = property(o, v, i, k);
    double grad[D]{};
    for (unsigned j = v.row[i]; j < v.row[i + 1]; ++j) {
      const int idx = v.incident[j];
      const auto& e = v.edges[abs(idx) - 1];
      const double mean = (idx > 0 ? 0.5 : -0.5) * (here + property(o, v, idx > 0 ? e.right : e.left, k));
      for (int d = 0; d < D; ++d) grad[d] += mean * e.normal[d];
    }
    for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j)
      for (int d = 0; d < D; ++d) grad[d] -= here * v.faces[j].normal[d];
    for (int d = 0; d < D; ++d) v.grad[(i * width + k) * D + d] = grad[d] / v.volume[i];
  }
}

template <int D>
__device__ void corrected(Options o, View<D> v, size_t i, size_t j, int k, double* g) {
  const unsigned width = D + 1 + o.scalars;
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
  const double eddy = o.sa ? 0.5 * (v.eddy[i] + v.eddy[j]) : 0.0;
  const double mu = (4.0 / 3.0) * (o.mu + eddy) + o.gamma * (o.mu / o.pr + eddy / o.prt);
  return 2 * area2 * mu / (v.state[i].rho + v.state[j].rho);
}

template <int D>
__device__ void viscousFlux(Options o, View<D> v, size_t i, size_t j, const State<D>& other,
                            const double* n, double* f) {
  double grad[(D + 1) * D], force[D];
  for (int k = 0; k <= D; ++k) corrected(o, v, i, j, k, grad + k * D);
  const double eddy = o.sa ? 0.5 * (v.eddy[i] + v.eddy[j]) : 0.0;
  stress<D>(grad, n, o.mu + eddy, force);
  /*--- SU2's far-field ghost copies both viscosities but leaves Cp and
   * conductivity zero. Boundary gradients are not skewness-corrected. ---*/
  const double heat = (i == j ? 0.5 : 1.0) * o.gamma / (o.gamma - 1) * o.gas * (o.mu / o.pr + eddy / o.prt);
  for (int d = 0; d < D; ++d) {
    f[d + 1] -= force[d];
    f[D + 1] -= 0.5 * (v.state[i].vel[d] + other.vel[d]) * force[d] + heat * grad[D * D + d] * n[d];
  }
}

/*--- Original SA without ft2, smooth walls, standard modified vorticity. ---*/
__device__ inline double fv1(double chi) {
  const double cube = chi * chi * chi;
  return cube / (cube + 7.1 * 7.1 * 7.1);
}

template <int D>
__device__ double saSource(Options o, View<D> v, size_t i) {
  const double distance = v.distance[i];
  if (distance <= 1e-10) return 0;
  const double nu = v.scalar[i], chi = nu * v.state[i].rho / o.mu;
  const double* grad = v.grad + i * (D + 2) * D;
  double omega2 = 0;
  for (int d = 0; d < D; ++d) {
    for (int k = 0; k < d; ++k) {
      const double w = grad[k * D + d] - grad[d * D + k];
      omega2 += w * w;
    }
  }
  constexpr double k2 = 0.41 * 0.41, cb1 = 0.1355, cb2 = 0.622, cw1 = cb1 / k2 + (1 + cb2) * 1.5;
  const double omega = sqrt(omega2), ratio = nu / (k2 * distance * distance);
  const double s = ratio * (1 - chi / (1 + chi * fv1(chi)));
  const double shat = fmax(1e-10, omega + (s >= -0.7 * omega ? s :
                           omega * (0.49 * omega + 0.9 * s) / (-0.5 * omega - s)));
  const double r = fmin(10.0, ratio / shat), g = r + 0.3 * (pow(r, 6) - r);
  const double fw = g * pow(65.0 / (pow(g, 6) + 64.0), 1.0 / 6.0);
  return cb1 * shat * nu - cw1 * fw * nu * nu / (distance * distance);
}

template <int D>
__global__ void scalarResidual(Options o, View<D> v) {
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
      /*--- SA includes the cb2 cross-diffusion contribution in each row's
       * oriented coefficient, not in the point source. ---*/
      const double diffusivity = o.sa ? 0.75 * (o.mu / ri + o.mu / rj + 1.622 * (yi + yj) - 1.244 * yi) : 0.5 * (ri + rj) * o.diffusion;
      sum += q * (q >= 0 ? yi * (o.sa ? 1 : ri) : yj * (o.sa ? 1 : rj)) - diffusivity * proj;
    }
    if (o.sa) sum -= saSource(o, v, i) * v.volume[i];
    bool wall = false;
    for (unsigned j = v.boundary[i]; j < v.boundary[i + 1]; ++j) {
      const auto& face = v.faces[j];
      if (face.wall) {
        wall = true;
        continue;
      }
      const auto& far = v.far[j];
      double q = 0;
      for (int d = 0; d < D; ++d) q -= 0.5 * (v.state[i].vel[d] + far.vel[d]) * face.normal[d];
      sum += q * (q >= 0 ? yi * (o.sa ? 1 : ri) : o.scalarInf[k] * (o.sa ? 1 : far.rho));
    }
    v.scalarRes[index] = wall && o.sa ? 0.0 : sum;
  }
}

template <int D>
__global__ void scalarUpdate(Options o, View<D> v) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= o.points) return;
  const double rho = v.state[i].rho;
  for (unsigned k = 0; k < o.scalars; ++k) {
    const size_t index = i * o.scalars + k;
    double& value = v.scalar[index];
    const double du = -o.scalarCfl * v.dt[i] / v.volume[i] * v.scalarRes[index];
    if (o.sa) {
      const double relax = fmin(1.0, o.maxSA / fabs(du / (value + o.epsilon)));
      if (relax >= 1e-10) value += du * relax;
      for (unsigned a = v.boundary[i]; a < v.boundary[i + 1]; ++a)
        if (v.faces[a].noSlip) value = 0;
      value = fmax(value, o.epsilon);
      v.eddy[i] = rho * value * fv1(value * rho / o.mu);
    } else {
      value = (rho * value + du) / rho;
    }
    if (!isfinite(value)) atomicExch(&v.report->failed, 1);
  }
}

template <int D>
__global__ void scalarStats(Options o, View<D> v) {
  __shared__ double sum[128], peak[128];
  __shared__ unsigned id[128];
  const unsigned t = threadIdx.x, k = blockIdx.x;
  double norm = 0, maximum = 0;
  unsigned location = 0;
  for (size_t i = t; i < o.points; i += blockDim.x) {
    const double r = fabs(v.scalarRes[i * o.scalars + k]);
    norm += r * r;
    if (r > maximum) {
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
      if (peak[t + stride] > peak[t]) {
        peak[t] = peak[t + stride];
        id[t] = id[t + stride];
      }
    }
  }
  if (!t) {
    if (!isfinite(sum[0])) atomicExch(&v.report->failed, 1);
    v.stats->rms[k] = fmax(o.epsilon * o.epsilon, sqrt(sum[0] / o.points));
    v.stats->maximum[k] = fmax(o.epsilon * o.epsilon, peak[0]);
    v.stats->location[k] = id[0];
  }
}
