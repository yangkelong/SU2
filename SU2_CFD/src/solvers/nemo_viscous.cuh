/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// Interior NEMO diffusion uses corrected gradients, while at a prescribed
// boundary the exterior gradient vanishes and the correction is omitted.
__global__ void Properties(size_t count, const Gas* gas, const double* v, int dim, Transport* z) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) z[i] = TransportProperties(*gas, v + i * (gas->ns + dim + 8), dim);
}

#include "nemo_diffusion.cuh"

template <unsigned ns, unsigned dim>
__global__ void ViscousEdges(size_t count, const Edge* edges, const Gas* gas, Options opts, Connectivity mesh,
                              const double* v, const double* ev, double* jac) {
  constexpr int nv = ns + dim + 2, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto& e = edges[i];
  const size_t l = e.left, r = e.right;
  double dx[dim], dist2 = 0.;
  for (unsigned d = 0; d < dim; ++d) {
    dx[d] = mesh.xyz[r * dim + d] - mesh.xyz[l * dim + d];
    dist2 += dx[d] * dx[d];
  }
  auto* f = mesh.viscFlux + i * nv;
  DiffusionFace a;
  DiffusionFlux(*gas, dim, opts.heavy, opts.massFractionGradient, e.normal, opts.coarse ? nullptr : dx,
                dist2, v + l * np, v + r * np, ev + l * ns, ev + r * ns, mesh.z[l], mesh.z[r],
                mesh.grad + l * np * dim, mesh.grad + r * np * dim, a, f);
  if (!jac) return;
  Derivatives<ns, dim> d;
  for (int side = 0; side < 2; ++side) {
    const size_t j = side ? r : l;
    d.Set(*gas, v + j * np, ev + j * ns);
    SubtractDiffusionJac(*gas, dim, !side, a, v + l * np, v + r * np, d.dt, d.dv, f,
                         jac + (2 * i + side) * nv * nv);
  }
}

__device__ __noinline__ void CatalyticFlux(const Gas& g, const Options& o, const Boundary& b, double area,
    const double* v, const double* next, const double* eve, const Transport& z, const double* dt, const double* dv,
    double* out, double* jac) {
  const int ns = g.ns, en = ns + o.dim, nv = en + 2;
  const double rho = v[nv + 1], dist = b.distance;
  double f[maxSpecies]{};
  if (o.superCatalytic) {
    double total = 0., dy[maxSpecies];
    for (int s = 0; s < ns; ++s) {
      dy[s] = (o.wallY[s] - next[s] / next[nv + 1]) / dist;
      total += rho * z.diff[s] * dy[s];
    }
    for (int s = 0; s < ns; ++s) f[s] = (rho * z.diff[s] * dy[s] - o.wallY[s] * total) * area;
    if (jac) {
      double wall[maxVar][maxVar]{};
      for (int i = 0; i < ns; ++i) {
        for (int j = 0; j < ns; ++j) wall[i][j] = -o.wallY[i] * rho * z.diff[j] / dist;
        wall[i][i] += rho * z.diff[i] / dist - total;
      }
      for (int i = 0; i < ns; ++i) {
        const auto& sp = g.species[i];
        const double h = SpeciesH(g, i, v[ns], eve[i]);
        for (int j = 0; j < ns; ++j) {
          wall[en][i] += wall[j][i] * h;
          wall[en + 1][i] += wall[j][i] * eve[i];
        }
        const double cv = VibElectronic(g, sp, v[ns + 1]).cv;
        wall[en][en] += f[i] / area * (g.ru / sp.mass + sp.cvTR);
        wall[en][en + 1] += f[i] / area * cv;
        wall[en + 1][en + 1] += f[i] / area * cv;
      }
      for (int i = 0; i < nv; ++i)
        for (int j = 0; j < nv; ++j) {
          double q = 0.;
          if (j < ns)
            for (int k = 0; k < ns; ++k) q += wall[i][k] * ((k == j ? 1. / rho : 0.) - o.wallY[k] / rho) * area;
          q += wall[i][en] * dt[j] * area;
          q += wall[i][en + 1] * dv[j] * area;
          jac[i * nv + j] -= q;
        }
    }
  } else {
    const double scale = o.catalyticEfficiency * rho * sqrt((g.ru / 1000.) * b.value / 2. / g.pi) * area;
    for (int s = 0; s < ns; ++s) {
      const auto& pair = g.transport.recombination[s];
      f[s] = pair[0] * scale * v[pair[1]] / rho * sqrt(1. / g.species[pair[1]].mass);
    }
  }
  for (int s = 0; s < ns; ++s) {
    out[s] -= f[s];
    // Retain both area factors in BC_IsothermalCatalytic_Wall.
    out[en] -= f[s] * SpeciesH(g, s, v[ns], eve[s]) * area;
    out[en + 1] -= f[s] * eve[s] * area;
  }
}

template <unsigned ns, unsigned dim>
__global__ void ViscousBoundaries(size_t count, const Gas* gas, Options opts, Connectivity mesh,
                                  const double* prim, const double* ev) {
  constexpr int en = ns + dim, nv = en + 2, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count || mesh.boundaryOffsets[i] == mesh.boundaryOffsets[i + 1]) return;
  const auto* v = prim + i * np;
  const auto* e = ev + i * ns;
  const auto* grad = mesh.grad + i * np * dim;
  const auto& z = mesh.z[i];
  Derivatives<ns, dim> d;
  if (mesh.viscBoundaryJac) d.Set(*gas, v, e);
  for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
    const auto& b = mesh.boundaries[p];
    double* out = mesh.viscBoundaryFlux + p * nv;
    double* jac = mesh.viscBoundaryJac ? mesh.viscBoundaryJac + p * nv * nv : nullptr;
    for (int k = 0; k < nv; ++k) out[k] = 0.;
    if (jac) for (int k = 0; k < nv * nv; ++k) jac[k] = 0.;
    if (b.exterior >= 0) {
      const auto& ghost = mesh.exterior[b.exterior];
      DiffusionFace a;
      double f[nv];
      DiffusionFlux(*gas, dim, opts.heavy, opts.massFractionGradient, b.normal, nullptr, b.distance * b.distance,
                    v, ghost.prim, e, ghost.eve, z, z, grad, nullptr, a, f);
      for (int k = 0; k < nv; ++k) out[k] = -f[k];
      if (jac) SubtractDiffusionJac(*gas, dim, true, a, v, ghost.prim, d.dt, d.dv, f, jac);
      continue;
    }
    if (!b.thermal()) continue;
    const double area = Area<dim>(b.normal);
    double dtn = 0., dvn = 0., theta = 0.;
    for (unsigned k = 0; k < dim; ++k) {
      // SU2 stores inward boundary normals. The packed normals point out.
      const double unit = -b.normal[k] / area;
      theta += unit * unit;
      dtn -= grad[ns * dim + k] * b.normal[k];
      dvn -= grad[(ns + 1) * dim + k] * b.normal[k];
    }
    if (b.exterior == Boundary::heat) {
      out[en] = -(z.ktr * dtn + z.kve * dvn + b.value * area);
      out[en + 1] = -(z.kve * dvn + b.value * area);
      continue;
    }
    const auto* next = prim + size_t(b.neighbor) * np;
    const double t = v[ns], tv = v[ns + 1];
    double target = b.value, targetV = b.value, penalty = 5.;
    if (b.exterior == Boundary::slip) {
      const double gamma = Gamma<ns, dim>(*gas, v);
      const double lambda = z.mu / v[nv + 1] * sqrt(gas->pi / (2 * opts.slipGasConstant * t));
      const double scale = 2 * gamma / (gamma + 1) / opts.prandtl * lambda;
      target += scale * dtn / area;
      if (dvn != 0. && v[nv + 5] > 0.) targetV += scale * z.kve * v[nv + 4] * dvn / (area * z.ktr * v[nv + 5]);
      // Maxwell slip. The momentum slots store prescribed Solution_Old
      // values for this wall, not a flux. The corresponding residual is zero.
      double normal[dim], traction[dim]{}, div = 0., normalStress = 0.;
      const auto* velocityGrad = grad + (ns + 2) * dim;
      for (unsigned a = 0; a < dim; ++a) {
        normal[a] = -b.normal[a] / area;
        div += velocityGrad[a * dim + a];
      }
      for (unsigned a = 0; a < dim; ++a) {
        for (unsigned h = 0; h < dim; ++h) {
          const double tau = z.mu * (velocityGrad[a * dim + h] + velocityGrad[h * dim + a]) -
                             (a == h ? (2. / 3.) * div * z.mu : 0.);
          traction[a] += tau * normal[h];
        }
        normalStress += traction[a] * normal[a];
      }
      for (unsigned a = 0; a < dim; ++a) {
        const double heat = -z.ktr * (grad[ns * dim + a] - dtn / area * normal[a]) -
                            z.kve * (grad[(ns + 1) * dim + a] - dvn / area * normal[a]);
        const double slip = lambda / z.mu * (traction[a] - normalStress * normal[a]) -
                            0.75 * (gamma - 1.) / gamma * opts.prandtl / v[nv] * heat;
        out[ns + a] = v[nv + 1] * (0.9 * v[ns + 2 + a] + 0.1 * slip);
      }
      penalty = 1.;
    }
    out[en] = -((z.ktr * (t - next[ns]) + z.kve * (tv - next[ns + 1])) +
                (z.ktr * (target - t) + z.kve * (targetV - tv)) * penalty) * area / b.distance;
    out[en + 1] = -(z.kve * (tv - next[ns + 1]) + z.kve * (targetV - tv) * penalty) * area / b.distance;
    if (jac && b.exterior == Boundary::isothermal) {
      for (int k = 0; k < nv; ++k) {
        jac[en * nv + k] = (z.ktr * theta / b.distance * d.dt[k] + z.kve * theta / b.distance * d.dv[k]) * area;
        jac[(en + 1) * nv + k] = z.kve * theta / b.distance * d.dv[k] * area;
      }
    }
    if (b.catalytic)
      CatalyticFlux(*gas, opts, b, area, v, next, e, z, d.dt, d.dv, out, jac);
  }
}

// Off-diagonal blocks are also read by the other endpoint during diagonal
// assembly. Apply wall constraints after that kernel to avoid a read/write race.
template <unsigned ns, unsigned dim>
__global__ void WallRows(size_t count, Connectivity mesh, double* jac) {
  constexpr int nv = ns + dim + 2;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
    const auto& b = mesh.boundaries[p];
    const int start = b.constrained(ns);
    if (start < 0) continue;
    for (size_t j = mesh.offsets[i]; j < mesh.offsets[i + 1]; ++j) {
      const int id = mesh.incidence[j];
      double* a = jac + (size_t(abs(id) - 1) * 2 + (id > 0)) * nv * nv;
      for (int k = 0; k < dim * nv; ++k) a[start * nv + k] = 0.;
    }
  }
}
