/* SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 */
#pragma once

// RecomputeConservativeVector and BC_Outlet call ComputeMixtureEnergies.
// This differs from the stored Cv used to recover translational temperature:
// the native AIR-7 table truncates the Cv loop before NO+, whereas its
// mixture energy evaluates the rotational degrees of freedom for every
// heavy species. Mutation++ includes electron energy in both equations.
__device__ inline double MixtureInternal(const Gas& g, int i, double t, double tv, double eve) {
  if (g.thermal.enabled)
    return su2::thermal::Properties(g.thermal, i, t, tv).h - g.ru * t / g.species[i].mass;
#ifdef SU2_CUDA_MPP
  if (g.mutation) return StaticEnergy(g, i, t, eve);
#endif
  const auto& sp = g.species[i];
  if (sp.electron) return 0.;
  if (!g.electrons) return StaticEnergy(g, i, t, eve);
  const double cv = (1.5 + g.transport.rotation[i] * .5) * g.ru / sp.mass;
  const double ef = sp.formation - g.ru / sp.mass * sp.reference;
  return cv * (t - sp.reference) + eve + ef;
}

__device__ inline double MixtureMode(const Gas& g, int i, double tv, double eve) {
#ifdef SU2_CUDA_MPP
  if (g.mutation) return eve;
#endif
  const auto& sp = g.species[i];
  return sp.electron ? 1.5 * g.ru / sp.mass * (tv - sp.reference) : eve;
}

// BC_Outlet uses total Mach for the switch, not the normal Mach. At subsonic
// outflow extrapolate both temperatures and composition; impose back pressure
// with the outgoing acoustic invariant. Native outlet numerics use free-stream
// mode energies on the right, even when extrapolating the primitives.
template <unsigned ns, unsigned dim>
__device__ const Exterior* ExteriorAt(const Boundary& b, Connectivity mesh, const Gas& gas,
                                     const double* v, Exterior& outside) {
  if (b.exterior >= 0) return mesh.exterior + b.exterior;
  if (b.exterior != Boundary::outlet) return nullptr;
  constexpr unsigned vel = ns + 2, p = vel + dim;
  auto* w = outside.prim;
  for (unsigned k = 0; k < p + 6; ++k) w[k] = v[k];
  for (unsigned s = 0; s < ns; ++s) outside.eve[s] = mesh.exterior[0].eve[s];
  double speed2 = 0, vn = 0;
  const double area = Area<dim>(b.normal);
  for (unsigned d = 0; d < dim; ++d) {
    speed2 += v[vel + d] * v[vel + d];
    vn += v[vel + d] * (b.normal[d] / area);
  }
  if (sqrt(speed2) >= v[p + 3]) return &outside;
  double rhoR = 0;
  for (unsigned s = 0; s < ns; ++s) rhoR += v[s] * gas.ru / gas.species[s].mass;
  const double gamma = 1 + rhoR / v[p + 4], gm = gamma - 1;
  const double entropy = v[p] * pow(1 / v[p + 1], gamma);
  const double density = pow(b.pressure / entropy, 1 / gamma);
  const double sound = sqrt(gamma * b.pressure / density);
  const double normal = vn + 2 * v[p + 3] / gm - 2 * sound / gm;
  speed2 = 0;
  for (unsigned d = 0; d < dim; ++d) {
    w[vel + d] += (normal - vn) * (b.normal[d] / area);
    speed2 += w[vel + d] * w[vel + d];
  }
  w[p] = b.pressure;
  w[p + 1] = density;
  w[p + 3] = sound;
  w[p + 4] = w[p + 5] = 0;
  double energy = 0;
  for (unsigned s = 0; s < ns; ++s) {
    const auto& sp = gas.species[s];
    w[s] = (v[s] / v[p + 1]) * density;
    const auto ve = VibElectronic(gas, sp, v[ns + 1]);
    if (s < ns - gas.electrons)
      w[p + 4] += w[s] * (gas.thermal.enabled ? su2::thermal::Properties(gas.thermal, s, v[ns], v[ns + 1]).cvtr
                                             : sp.cvTR);
    w[p + 5] += w[s] * ve.cv;
    energy += w[s] * MixtureInternal(gas, s, v[ns], v[ns + 1], ve.energy);
  }
  w[p + 2] = ((energy / density + 0.5 * speed2) * density + b.pressure) / density;
  return &outside;
}
