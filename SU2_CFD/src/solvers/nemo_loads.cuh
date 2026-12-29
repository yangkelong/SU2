/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Force, moment and centre-of-pressure sums follow AccumulateMoment.
// Surface normals in Boundary point out of the control volume.
template <unsigned dim>
__device__ void AddSurfaceForce(const double* f, const double* xyz, const double* origin, double length, double* out) {
  for (int d = 0; d < dim; ++d) out[d] += f[d];
  if constexpr (dim == 3) {
    out[3] += (f[2] * (xyz[1] - origin[1]) - f[1] * (xyz[2] - origin[2])) / length;
    out[4] += (f[0] * (xyz[2] - origin[2]) - f[2] * (xyz[0] - origin[0])) / length;
    out[7] -= f[1] * xyz[2];
    out[8] += f[2] * xyz[1];
    out[11] -= f[2] * xyz[0];
    out[9] += f[0] * xyz[2];
  }
  out[5] += (f[1] * (xyz[0] - origin[0]) - f[0] * (xyz[1] - origin[1])) / length;
  out[12] -= f[0] * xyz[1];
  out[13] += f[1] * xyz[0];
}

template <class Integral>
__device__ void SumSurface(const Integral& local, Integral* result) {
  __shared__ double partial[threads / 32][Integral::count];
  const int lane = threadIdx.x % 32;
  for (unsigned k = 0; k < Integral::count; ++k) {
    double value = local.data[k];
    for (int width = 16; width; width /= 2) value += __shfl_down_sync(0xffffffff, value, width);
    if (!lane) partial[threadIdx.x / 32][k] = value;
  }
  __syncthreads();
  if (threadIdx.x < Integral::count) {
    double value = 0.;
    for (unsigned warp = 0; warp < threads / 32; ++warp) value += partial[warp][threadIdx.x];
    result[blockIdx.x].data[threadIdx.x] = value;
  }
}

template <class Integral>
__global__ void SurfaceTotals(const SurfaceRange* ranges, const Integral* patches, Integral* result) {
  const auto& range = ranges[blockIdx.x];
  Integral local{};
  for (size_t j = range.begin + threadIdx.x; j < range.end; j += blockDim.x)
    for (unsigned k = 0; k < Integral::count; ++k) local.data[k] += patches[j].data[k];
  SumSurface(local, result);
}

// CFlowOutput::SetAnalyzeSurface uses the configured gas constant and
// gamma for these diagnostics, not the local two-temperature EOS.
__global__ void AnalyzePatches(const SurfaceRange* patches, const AnalysisPoint* points,
                               const double* prim, unsigned ns, unsigned dim, double gasConstant,
                               double gamma, bool massWeight, SurfaceIntegral* sums) {
  using S = SurfaceIntegral;
  const auto range = patches[blockIdx.x];
  const unsigned nv = ns + dim + 2;
  S local{};
  for (size_t j = range.begin + threadIdx.x; j < range.end; j += blockDim.x) {
    const auto& point = points[j];
    const auto* v = prim + point.point * (nv + 6);
    const double rho = v[nv + 1], pressure = v[nv];
    double area2 = 0., vn = 0., mass = 0., velocity2 = 0.;
    for (unsigned k = 0; k < dim; ++k) {
      const double u = v[ns + 2 + k], normal = point.normal[k];
      area2 += normal * normal;
      velocity2 += u * u;
      vn += u * normal;
      mass += normal * rho * u;
    }
    const double area = sqrt(area2);
    if (area == 0.) continue;
    vn /= area;
    double transverse2 = 0.;
    for (unsigned k = 0; k < dim; ++k) {
      const double tangent = v[ns + 2 + k] - vn * point.normal[k] / area;
      transverse2 += tangent * tangent;
    }
    const double weight = massWeight ? fabs(mass) : area;
    const double mach = sqrt(velocity2) / v[nv + 3];
    const double temperature = pressure / (gasConstant * rho);
    const double ratio = 1. + mach * mach * .5 * (gamma - 1.);
    local.data[S::area] += area;
    local.data[S::mass] += mass;
    local.data[S::absMass] += fabs(mass);
    local.data[S::mach] += mach * weight;
    local.data[S::temperature] += temperature * weight;
    local.data[S::density] += rho * weight;
    local.data[S::enthalpy] += v[nv + 2] * weight;
    local.data[S::normal] += vn * weight;
    local.data[S::stream2] += vn * vn * area;
    local.data[S::transverse2] += transverse2 * area;
    local.data[S::pressure] += pressure * weight;
    local.data[S::totalT] += temperature * ratio * weight;
    local.data[S::totalP] += pressure * pow(ratio, gamma / (gamma - 1.)) * weight;
  }
  SumSurface(local, sums);
}

template <unsigned ns, unsigned dim>
__global__ void SurfaceLoads(const Gas* gas, const SurfacePatch* patches, const SurfacePoint* points,
                             Connectivity mesh, const double* prim, const double* eve, double pressure,
                             double factor, double length, bool axisymmetric, bool massFractionGradient, Load* result) {
  constexpr unsigned nv = ns + dim + 2, np = nv + 6;
  const auto& patch = patches[blockIdx.x];
  Load local{};
  for (size_t j = patch.begin + threadIdx.x; j < patch.end; j += blockDim.x) {
    const auto& point = points[j];
    const auto& b = mesh.boundaries[point.boundary];
    const auto i = point.point;
    const auto* v = prim + i * np;
    const double scale = factor * (axisymmetric ? 2. * gas->pi * point.coord[1] : 1.);
    double f[dim];
    for (int d = 0; d < dim; ++d) f[d] = (v[nv] - pressure) * b.normal[d] * scale;
    AddSurfaceForce<dim>(f, point.coord, patch.origin, length, local.data);
    if (patch.momentum) {
      double mass = 0.;
      for (int d = 0; d < dim; ++d) mass += b.normal[d] * v[ns + 2 + d] * v[nv + 1];
      for (int d = 0; d < dim; ++d) f[d] = mass * v[ns + 2 + d] * scale;
      AddSurfaceForce<dim>(f, point.coord, patch.origin, length, local.data + Load::stride);
    }
    if (!patch.viscous) continue;
    const double area = Area<dim>(b.normal);
    const auto& z = mesh.z[i];
    const auto* grad = mesh.grad + i * np * dim;
    const auto* vel = grad + (ns + 2) * dim;
    double div = 0., heat = 0.;
    for (int d = 0; d < dim; ++d) div += vel[d * dim + d];
    for (int d = 0; d < dim; ++d) {
      f[d] = 0.;
      for (int e = 0; e < dim; ++e) {
        const double tau = z.mu * (vel[d * dim + e] + vel[e * dim + d]) - (d == e ? (2. / 3.) * div * z.mu : 0.);
        f[d] -= tau * b.normal[e] * scale;
      }
      heat -= (z.ktr * grad[ns * dim + d] + z.kve * grad[(ns + 1) * dim + d]) * b.normal[d] / area;
    }
    if (b.catalytic) {
      for (int s = 0; s < ns; ++s) {
        const auto& sp = gas->species[s];
#ifdef SU2_CUDA_MPP
        const double h = gas->mutation ? SpeciesH(*gas, s, v[ns], eve[i * ns + s]) :
#else
        const double h =
#endif
            (gas->ru / sp.mass + sp.cvTR) * v[ns] + sp.formation + eve[i * ns + s];
        for (int d = 0; d < dim; ++d) {
          const double rhodY = massFractionGradient
                                   ? v[nv + 1] * grad[s * dim + d]
                                   : grad[s * dim + d] - v[s] * grad[(nv + 1) * dim + d] / v[nv + 1];
          heat -= z.diff[s] * h * rhodY * b.normal[d] / area;
        }
      }
    }
    AddSurfaceForce<dim>(f, point.coord, patch.origin, length, local.data + 2 * Load::stride);
    local.data[Load::heat] += heat * area;
    const double q4 = (heat * heat) * (heat * heat);
    local.data[Load::heat + 1] += q4 * q4;
  }
  SumSurface(local, result);
}
