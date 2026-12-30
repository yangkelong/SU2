/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// The characteristic schemes use both reconstructed primitives and
// conservatives. Preserve SU2's independent reconstruction of rho and rho_s.
template <unsigned ns, unsigned dim>
__device__ void FaceState(const Gas& g, const double* v, double* u, double* eve) {
  constexpr int en = ns + dim;
  const double rho = v[en + 3];
  double energy = 0., vib = 0., rhoSum = 0., vv = 0.;
  for (unsigned s = 0; s < ns; ++s) {
    const auto& sp = g.species[s];
    u[s] = v[s];
    rhoSum += v[s];
    eve[s] = VibElectronic(g, sp, v[ns + 1]).energy;
    energy += v[s] * MixtureInternal(g, s, v[ns], v[ns + 1], eve[s]);
    vib += v[s] * MixtureMode(g, s, v[ns + 1], eve[s]);
  }
  for (unsigned k = ns; k < en; ++k) {
    u[k] = rho * v[k + 2];
    vv += v[k + 2] * v[k + 2];
  }
  u[en] = rho * (energy / rhoSum + 0.5 * vv);
  u[en + 1] = rho * (vib / rhoSum);
}

template <unsigned ns, unsigned dim>
__device__ double Gamma(const Gas& g, const double* v) {
  double r = 0., cv = 0.;
  for (unsigned s = 0; s < ns; ++s) {
    r += v[s] * g.ru / g.species[s].mass;
    // ComputeGamma calls ComputerhoCvtr, which sums only the nHeavy prefix.
    if (s < ns - g.electrons)
      cv += v[s] * (g.thermal.enabled ? su2::thermal::Properties(g.thermal, s, v[ns], v[ns + 1]).cvtr
                                      : g.species[s].cvTR);
  }
  return 1. + r / cv;
}

template <unsigned ns, unsigned dim>
__device__ void PhysicalFlux(const double* u, const double* v, const double* normal, double* f) {
  constexpr int en = ns + dim;
  const double rho = v[en + 3];
  for (int i = 0; i < en + 2; ++i) f[i] = 0.;
  for (unsigned k = 0; k < dim; ++k) {
    const double vel = v[ns + 2 + k];
    for (unsigned s = 0; s < ns; ++s) f[s] += v[s] * vel * normal[k];
    for (unsigned j = 0; j < dim; ++j)
      f[ns + j] += (rho * vel * v[ns + 2 + j] + (j == k ? v[en + 2] : 0.)) * normal[k];
    f[en] += rho * vel * v[en + 4] * normal[k];
    f[en + 1] += u[en + 1] * vel * normal[k];
  }
}

template <unsigned ns, unsigned dim>
__device__ void HalfJacobian(const double* u, const double* v, const double* dp, const double* normal, double* jac) {
  constexpr int en = ns + dim, nv = en + 2;
  const double rho = v[nv + 1], vn = Projection<ns, dim>(v, normal);
  for (int i = 0; i < nv; ++i) {
    const double ratio = i < ns ? v[i] / rho : i < en ? v[i + 2] : i == en ? v[nv + 2] : u[en + 1] / rho;
    const double p = i == en ? vn : (i >= ns && i < en) ? normal[i - ns] : 0.;
    for (int j = 0; j < nv; ++j) {
      const double dv = j < ns ? -vn : j < en ? normal[j - ns] : 0.;
      jac[i * nv + j] = 0.5 * ((i == j ? vn : 0.) + ratio * dv + p * dp[j]);
    }
  }
}

// P and inverse P are shared between Roe and both MSW half-fluxes. Runtime
// extents here avoid generating eight copies of the dense spectral product.
__device__ __noinline__ void Characteristic(int ns, int dim, const double* u, const double* v, const double* dp,
                                           const double* n, const double* lambda, double* out) {
  const int en = ns + dim, last = en + 1, nv = en + 2;
  const double rho = v[nv + 1], a = v[nv + 3], a2 = a * a, ev = u[last] / rho;
  double p[maxVar][maxVar]{}, inv[maxVar][maxVar]{}, tangents[2][3]{};
  auto* l = tangents[0];
  if (dim == 2) {
    l[0] = -n[1];
    l[1] = n[0];
  } else {
    l[1] = -n[2];
    l[2] = n[1];
    if (l[1] == 0 && l[2] == 0) l[2] = n[0];
    for (int d = 0; d < 3; ++d)
      tangents[1][d] = n[(d + 1) % 3] * l[(d + 2) % 3] - n[(d + 2) % 3] * l[(d + 1) % 3];
  }
  for (int k = 0; k < dim - 1; ++k) {
    auto* t = tangents[k];
    double mag = 0, vt = 0;
    for (int d = 0; d < dim; ++d) mag += t[d] * t[d];
    mag = sqrt(mag);
    for (int d = 0; d < dim; ++d) {
      t[d] /= mag;
      vt += v[ns + 2 + d] * t[d];
      p[ns + d][ns + k] = inv[ns + k][ns + d] = t[d];
    }
    p[en][ns + k] = vt;
    for (int s = 0; s < ns; ++s) inv[ns + k][s] = -vt;
  }
  double vv = 0, vn = 0;
  for (int i = ns; i < en; ++i) {
    vv += v[i + 2] * v[i + 2];
    vn += v[i + 2] * n[i - ns];
  }
  for (int s = 0; s < ns; ++s) {
    p[s][s] = 1 / a2;
    for (int i = ns; i < en; ++i) p[i][s] = v[i + 2] / a2;
    p[en][s] = (dp[en] * vv - dp[s]) / (dp[en] * a2);
    for (int j = 0; j < nv; ++j) inv[s][j] = -(v[s] / rho) * dp[j];
    inv[s][s] += a2;
  }
  for (int k = en - 1; k <= en; ++k) {
    const double c = k == en - 1 ? a : -a;
    for (int s = 0; s < ns; ++s) p[s][k] = v[s] / (2 * rho * a2);
    for (int i = ns; i < en; ++i) p[i][k] = (v[i + 2] + c * n[i - ns]) / (2 * a2);
    p[en][k] = (v[nv + 2] + c * vn) / (2 * a2);
    p[last][k] = ev / (2 * a2);
    for (int j = 0; j < nv; ++j) inv[k][j] = dp[j] + c * (j < ns ? -vn : j < en ? n[j - ns] : 0.);
  }
  p[en][last] = -dp[last] / (dp[en] * a2);
  p[last][last] = 1 / a2;
  for (int j = 0; j < nv; ++j) inv[last][j] = -ev * dp[j];
  inv[last][last] += a2;
  for (int i = 0; i < nv; ++i)
    for (int j = 0; j < nv; ++j) {
      double m = 0.;
      for (int k = 0; k < nv; ++k) m += p[i][k] * lambda[k] * inv[k][j];
      out[i * nv + j] = m;
    }
}

template <unsigned ns, unsigned dim>
__device__ void MixedDerivative(const Gas& gas, const double* v, Derivatives<ns, dim>& d) {
  double ev[ns];
  for (unsigned s = 0; s < ns; ++s) ev[s] = VibElectronic(gas, gas.species[s], v[ns + 1]).energy;
  d.Set(gas, v, ev);
}

template <unsigned ns, unsigned dim>
__device__ __noinline__ void SpectralFlux(const Gas& gas, Options opt, const double* normal, const double* ul,
    const double* ur, const double* l, const double* r, const double* dpl, const double* dpr,
    double* flux, double* jl, double* jr) {
  constexpr int en = ns + dim, nv = en + 2, np = nv + 6;
  const bool roe = opt.flux == Flux::Roe;
  const double area = Area<dim>(normal);
  double n[dim], v[np], u[nv], eigen[nv], matrix[nv * nv];
  for (unsigned d = 0; d < dim; ++d) n[d] = normal[d] / area;
  const double vl = Projection<ns, dim>(l, n), vr = Projection<ns, dim>(r, n);
  const double ratio = sqrt(fabs(r[nv + 1] / l[nv + 1]));
  const double delta = opt.mswAlpha * (fabs(r[nv] - l[nv]) / fmin(l[nv], r[nv]));
  const double w = 0.5 / (delta * delta + 1);
  if (roe) {
    double fr[nv];
    PhysicalFlux<ns, dim>(ul, l, normal, flux);
    PhysicalFlux<ns, dim>(ur, r, normal, fr);
    for (int i = 0; i < nv; ++i) flux[i] = 0.5 * (flux[i] + fr[i]);
    if (jl) HalfJacobian<ns, dim>(ul, l, dpl, normal, jl);
    if (jr) HalfJacobian<ns, dim>(ur, r, dpr, normal, jr);
  } else {
    for (int i = 0; i < nv; ++i) flux[i] = 0.;
  }
  for (int side = 0; side < (roe ? 1 : 2); ++side) {
    const double wl = side ? w : 1. - w, wr = side ? 1. - w : w;
    for (int i = 0; i < np; ++i)
      v[i] = roe ? (ratio * r[i] + l[i]) / (ratio + 1) : wl * l[i] + wr * r[i];
    for (int i = 0; i < nv; ++i)
      u[i] = roe ? (ratio * ur[i] + ul[i]) / (ratio + 1) : wl * ul[i] + wr * ur[i];
    Derivatives<ns, dim> d;
    MixedDerivative(gas, v, d);
    const double vn = roe ? Projection<ns, dim>(v, n) : wl * vl + wr * vr;
    const double a = roe ? sqrt((1 + d.dp[en]) * v[nv] / v[nv + 1]) : v[nv + 3];
    for (int k = 0; k < nv; ++k) {
      const double sign = k == en - 1 ? 1. : k == en ? -1. : 0.;
      const double speed = vn + sign * a;
      if (roe) {
        const double eps = 4 * fmax(0., fmax(speed - (vl + sign * l[nv + 3]), vr + sign * r[nv + 3] - speed));
        eigen[k] = fabs(speed) < eps ? (speed * speed + eps * eps) / (2 * eps) : fabs(speed);
      } else {
        eigen[k] = 0.5 * (speed + (side ? -fabs(speed) : fabs(speed)));
      }
    }
    Characteristic(ns, dim, u, v, d.dp, n, eigen, matrix);
    for (int i = 0; i < nv; ++i) {
      double sum = 0.;
      for (int j = 0; j < nv; ++j) {
        const int q = i * nv + j;
        const double m = matrix[q];
        if (roe) {
          flux[i] -= 0.5 * m * (ur[j] - ul[j]) * area;
          if (jl) jl[q] += 0.5 * m * area;
          if (jr) jr[q] -= 0.5 * m * area;
        } else {
          sum += m * (side ? ur[j] : ul[j]) * area;
          if (side ? jr : jl) (side ? jr : jl)[q] = m * area;
        }
      }
      if (!roe) flux[i] += sum;
    }
  }
}

template <unsigned ns, unsigned dim>
__device__ __noinline__ void Lax(const Gas& gas, Options opt, const double* normal, const double* ul,
    const double* ur, const double* l, const double* r, const double* dpl, const double* dpr, double sl, double sr,
    double nl, double nr, double* flux, double* jl, double* jr) {
  constexpr int en = ns + dim, nv = en + 2;
  double u[nv], v[nv + 6];
  for (int j = 0; j < nv; ++j) u[j] = 0.5 * (ul[j] + ur[j]);
  for (int j = 0; j < nv + 6; ++j) v[j] = 0.5 * (l[j] + r[j]);
  PhysicalFlux<ns, dim>(u, v, normal, flux);
  const double area = Area<dim>(normal);
  const double left = fabs(Projection<ns, dim>(l, normal)) + area * l[nv + 3];
  const double right = fabs(Projection<ns, dim>(r, normal)) + area * r[nv + 3];
  const double mean = 0.5 * (left + right);
  const double pl = pow(sl / (4 * mean + 1.e-16), 0.3), pr = pow(sr / (4 * mean + 1.e-16), 0.3);
  const double stretch = 4 * pl * pr / (pl + pr + 1.e-16);
  const double eps = opt.lax * (3 * (nl + nr) / (nl * nr)) * dim / 3.;
  for (int j = 0; j < nv; ++j) {
    const double du = j == en ? l[nv + 1] * l[nv + 2] - r[nv + 1] * r[nv + 2] : ul[j] - ur[j];
    flux[j] += eps * du * stretch * mean;
  }
  if (!jl) return;
  Derivatives<ns, dim> d;
  MixedDerivative(gas, v, d);
  HalfJacobian<ns, dim>(u, v, d.dp, normal, jl);
  for (int j = 0; j < nv * nv; ++j) jr[j] = jl[j];
  const double c = eps * stretch * mean;
  for (int j = 0; j < nv; ++j) {
    jl[j * nv + j] += c;
    jr[j * nv + j] -= c;
    jl[en * nv + j] += c * dpl[j];
    // CCentLax_NEMO uses the energy derivative for the right momentum columns.
    jr[en * nv + j] -= c * dpr[j >= ns && j < en ? en : j];
  }
}

__device__ inline void PlusSplit(double m, double sign, double alpha, double& mass, double& press) {
  if (fabs(m) <= 1.) {
    const double b = 0.25 * (m + sign) * (m + sign), c = m * m - 1.;
    mass = sign * (b + 0.125 * c * c);
    press = b * (2. - sign * m) + sign * alpha * m * c * c;
  } else {
    mass = 0.5 * (m + sign * fabs(m));
    press = mass / m;
  }
}

template <unsigned ns, unsigned dim>
__device__ __noinline__ void PlusFlux(const Gas& gas, Options opt, const double* normal, const double* l,
    const double* r, const double* el, const double* er, const Derivatives<ns, dim>& dl, const Derivatives<ns, dim>& dr,
    double sensor, double* flux, double* jl, double* jr) {
  constexpr int en = ns + dim, nv = en + 2;
  constexpr double pi = 3.14159265358979323846;
  AusmInterface<ns, dim> face(normal, l, r);
  const bool plusM = opt.flux == Flux::PlusM;
  const double gl = Gamma<ns, dim>(gas, l), gr = Gamma<ns, dim>(gas, r);
  const double gamma = 0.5 * (gl + gr), rho = 0.5 * (l[nv + 1] + r[nv + 1]);
  double a;
  if (plusM) {
    const double c = sqrt((l[nv + 2] + r[nv + 2]) * (gamma - 1.) / (gamma + 1.));
    a = c * c / fmax(c, fabs(face.vl + face.vr >= 0 ? face.vl : face.vr));
  } else {
    const double cl = sqrt(2. * (gl - 1.) / (gl + 1.) * l[nv + 2]);
    const double cr = sqrt(2. * (gr - 1.) / (gr + 1.) * r[nv + 2]);
    a = fmin(cl * cl / fmax(cl, face.vl), cr * cr / fmax(cr, -face.vr));
  }
  double vvL = 0., vvR = 0.;
  for (int i = ns; i < en; ++i) {
    vvL += l[i + 2] * l[i + 2];
    vvR += r[i + 2] * r[i + 2];
  }
  const double vv = 0.5 * (vvL + vvR), minf2 = opt.mach * opt.mach;
  face.a = face.vl / a;
  face.b = face.vr / a;
  const double m2 = plusM ? vv / (a * a) : 0.5 * (face.a * face.a + face.b * face.b);
  const double mref2 = fmin(1., fmax(m2, minf2));
  const double fa = 2. * sqrt(mref2) - mref2;
  const double alpha = 3. / 16. * (-4. + 5. * fa * fa);
  double pl, pr;
  PlusSplit(face.a, 1., alpha, face.ml, pl);
  PlusSplit(face.b, -1., alpha, face.mr, pr);
  const double f = 0.5 * (1. - cos(pi * fmin(1., fmax(fabs(face.a), fabs(face.b)))));
  const double g = 0.5 * (1. + cos(pi * sensor));
  const double pressure = 0.5 * (l[nv] + r[nv]);
  const double dp = r[nv] - l[nv];
  const double mp = plusM ? -0.5 * (1 - f) * dp / (rho * a * a) * (1 - g)
                          : -(0.25 / fa) * fmax(1. - m2, 0.) * dp / (rho * a * a);
  face.ml = face.ml + face.mr + mp;
  face.mr = 0.;
  const double correction = plusM ? fmin(1., fmax(f, minf2)) * (pl + pr - 1.) * pressure
                                  : sqrt(vv) * (pl + pr - 1.) * rho * a;
  const double pf = pressure - 0.5 * (pl - pr) * dp + correction;
  const double mass = face.ml * a, fl = mass + fabs(mass), fr = mass - fabs(mass);
  double evl = 0., evr = 0.;
  for (unsigned s = 0; s < ns; ++s) {
    flux[s] = 0.5 * (fl * l[s] + fr * r[s]) * face.area;
    evl += l[s] * el[s] / l[nv + 1];
    evr += r[s] * er[s] / r[nv + 1];
  }
  for (int i = ns; i < en; ++i) {
    const double normal = face.unit[i - ns];
    const double dv = (r[i + 2] - face.vr * normal) - (l[i + 2] + face.vl * normal);
    const double pu = plusM ? -g * gamma * pressure / a * pl * pr * dv : 0.;
    flux[i] = 0.5 * (fl * (l[nv + 1] * l[i + 2]) + fr * (r[nv + 1] * r[i + 2])) * face.area;
    flux[i] += (pf * normal + pu) * face.area;
  }
  flux[en] = 0.5 * (fl * (l[nv + 1] * l[nv + 2]) + fr * (r[nv + 1] * r[nv + 2])) * face.area;
  flux[en + 1] = 0.5 * (fl * (l[nv + 1] * evl) + fr * (r[nv + 1] * evr)) * face.area;
  if (jl) FaceJacobian<ns, dim, true>(gas, face, l, r, el, er, dl, jl, a);
  if (jr) FaceJacobian<ns, dim, false>(gas, face, l, r, el, er, dr, jr, a);
}

template <unsigned ns, unsigned dim>
__device__ __noinline__ void Convect(const Gas& gas, Options opt, const double* normal, const double* ul,
    const double* ur, const double* l, const double* r, const double* el, const double* er, bool nodeL, bool nodeR,
    double sl, double sr, double nl, double nr, double* flux, double* jl, double* jr) {
  Derivatives<ns, dim> dl, dr;
  if (jl) {
    if (nodeL || opt.faceJac) dl.Set(gas, l, el);
    else dl.SetExtrapolated(gas, l);
  }
  if (jr) {
    if (nodeR || opt.faceJac) dr.Set(gas, r, er);
    else dr.SetExtrapolated(gas, r);
  }
  if (opt.flux == Flux::Roe || opt.flux == Flux::Msw)
    SpectralFlux<ns, dim>(gas, opt, normal, ul, ur, l, r, dl.dp, dr.dp, flux, jl, jr);
  else if (opt.flux == Flux::Lax)
    Lax<ns, dim>(gas, opt, normal, ul, ur, l, r, dl.dp, dr.dp, sl, sr, nl, nr, flux, jl, jr);
  else
    PlusFlux<ns, dim>(gas, opt, normal, l, r, el, er, dl, dr, fmin(sl, sr), flux, jl, jr);
}

template <unsigned ns, unsigned dim>
__global__ void PressureSensor(size_t count, const Edge* edges, Connectivity mesh, const double* v, double* aux) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  constexpr int p = ns + dim + 2, np = p + 6;
  double sensor = 1.;
  for (size_t k = mesh.offsets[i]; k < mesh.offsets[i + 1]; ++k) {
    const int id = mesh.neighbors[k];
    const auto& e = edges[abs(id) - 1];
    const double r = v[(id > 0 ? e.right : e.left) * size_t(np) + p] / v[i * np + p];
    sensor = fmin(sensor, fmin(r, 1. / r));
  }
  aux[i] = sensor;
}

template <unsigned ns, unsigned dim>
__global__ void OtherFaces(size_t count, const Edge* edges, const Gas* gas, Options opt, Connectivity mesh,
    Reconstruction<ns, dim, false> rec, const double* u, const double* v, const double* eve, const double* aux,
    double* flux, double* jac) {
  constexpr int nv = ns + dim + 2, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto& e = edges[i];
  const size_t a = e.left, b = e.right;
  const bool firstL = !rec.fallback || rec.fallback[2 * i], firstR = !rec.fallback || rec.fallback[2 * i + 1];
  double vl[np], vr[np], ul[nv], ur[nv], el[ns], er[ns];
  const double factor = firstL && firstR ? 0. : rec.Factor(a, b);
  if (!firstL) {
    rec.Extrapolate(a, b, factor, vl, nullptr, opt.positivity);
    FaceState<ns, dim>(*gas, vl, ul, el);
  }
  if (!firstR) {
    rec.Extrapolate(b, a, factor, vr, nullptr, opt.positivity);
    FaceState<ns, dim>(*gas, vr, ur, er);
  }
  double* block = jac ? jac + 2 * i * nv * nv : nullptr;
  Convect<ns, dim>(*gas, opt, e.normal, firstL ? u + a * nv : ul, firstR ? u + b * nv : ur,
      firstL ? v + a * np : vl, firstR ? v + b * np : vr, firstL ? eve + a * ns : el, firstR ? eve + b * ns : er,
      firstL, firstR, aux ? aux[a] : 0., aux ? aux[b] : 0., mesh.Degree(a),
      mesh.Degree(b), flux + i * nv, block, block ? block + nv * nv : nullptr);
}

template <unsigned ns, unsigned dim>
__global__ void OtherBoundary(size_t count, const Gas* gas, Options opt, Connectivity mesh, const double* u,
                              const double* v, const double* eve, const double* aux) {
  constexpr int nv = ns + dim + 2, np = nv + 6;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count || mesh.boundaryOffsets[i] == mesh.boundaryOffsets[i + 1]) return;
  if (opt.flux == Flux::Lax) opt.flux = Flux::Roe;
  const double sensor = aux ? aux[i] : 0.;
  for (size_t p = mesh.boundaryOffsets[i]; p < mesh.boundaryOffsets[i + 1]; ++p) {
    const auto& b = mesh.boundaries[p];
    if (b.exterior == Boundary::wall || b.thermal()) continue;
    Exterior outside;
    const auto* l = v + i * np;
    const auto* ghost = ExteriorAt<ns, dim>(b, mesh, *gas, l, outside);
    if (b.exterior == Boundary::outlet) {
      double ev[ns];
      FaceState<ns, dim>(*gas, outside.prim, outside.cons, ev);
    }
    Convect<ns, dim>(*gas, opt, b.normal, u + i * nv, ghost ? ghost->cons : u + i * nv, l,
        ghost ? ghost->prim : l, eve + i * ns, ghost ? ghost->eve : eve + i * ns, true, true,
        sensor, sensor, 0, 0, mesh.boundaryFlux + p * nv, mesh.boundaryJac ? mesh.boundaryJac + p * nv * nv : nullptr,
        nullptr);
  }
}
