#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Independent neutral AIR-5 two-temperature equations and relaxation tests.

Run python3 thermal_reference.py species_thermo_data air5.mech for CPU checks.
The first argument is the original local three-interval thermodynamic dataset.
The second is the TABLE_2T chemistry file prepared with prepare_air5.py.
No executable, converted thermodynamic table or accelerator is used here.

All inputs and outputs use SI units, with masses in kg/kmol. Five-vectors
use N2, O2, NO, N, O order. rho means species densities, density means their
sum, rhoE excludes kinetic energy, h and eve are specific to each species.
"""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import oracle, prepare_air5
else:
    import oracle
    import prepare_air5

RU = 6.022169e26 * 1.380622e-23
TREF = 298.16
AIR = (.77, .23, 0., 0., 0.)


def properties(path):
    """Read masses, relaxation data and dimensionless polynomials from the input."""
    lines = prepare_air5.lines(path)
    tables = prepare_air5.thermodynamics(path)
    values = []
    for i, name in enumerate(oracle.SPECIES):
        start = lines.index(name) + 2
        block = ' '.join(lines[start:lines.index('/', start)])
        data = dict(re.findall(r'\b(mol_wt|alantel|cprt0)\s*=\s*([^,\s]+)', block.lower()))
        data = {k: float(v.replace('d', 'e')) for k, v in data.items()}
        cp0 = data.get('cprt0', 0.)
        if cp0 < 1.:
            cp0 = 3.5 if i < 3 else 2.5
        values.append((data['mol_wt'], data['alantel'] if i < 3 else 0., cp0))
    inputs = np.asarray(values)
    fits = np.array([tables[name] for name in oracle.SPECIES])
    if (not np.isfinite(inputs).all() or np.any(inputs[:, 0] <= 0.) or np.any(inputs[:3, 1] <= 0.)
            or not np.all(fits[:, :, 10:] == fits[0, :, 10:])):
        raise ValueError('Expected positive masses and molecular relaxation data with common fit ranges')
    if not np.allclose(prepare_air5.NU @ inputs[:, 0], 0., atol=1e-11):
        raise ValueError('Molecular masses inconsistent with AIR-5 reactions')
    return inputs.T, fits


class Model:
    def __init__(self, thermo_path, mechanism_path):
        (self.mass, alantel, cp0), fits = properties(Path(thermo_path))
        self.r = RU/self.mass
        self.cp0 = self.r*cp0
        self.bounds = np.r_[fits[0, 0, 10], fits[0, :, 11]]
        self.fits = fits[:, :, :10].transpose(1, 0, 2)
        self.hf = self.curve(TREF)[1]

        # Relative collision masses for each molecule against all five partners.
        molecules = self.mass[:3, None]
        mu = 1./(1./molecules + 1./self.mass)
        self.a_mw = alantel[:3, None]*np.sqrt(2.*mu/molecules)
        self.b_mw = .015*mu**.25
        rates = oracle.read_table(Path(mechanism_path))
        self.rate, self.eff, self.fit_k = [np.array(x, dtype=float) for x in zip(*rates)]

    def curve(self, tv):
        """Equilibrium Cp and enthalpy at Tv, including the specified 1% blend."""
        x = min(max(tv, self.bounds[0]), self.bounds[-1])
        k = max(0, int(np.searchsorted(self.bounds, x))-1)
        row = self.fits[k]
        # A breakpoint itself belongs to the lower range. The specified
        # adjacent-fit weight is zero there and reaches 1/2 at the band edge.
        for j, bound in enumerate(self.bounds[1:-1], 1):
            width = .01*bound
            if bound-width < tv <= bound+width:
                frac = abs(tv-bound)/(2.*width)
                row = row + frac*(self.fits[j if tv <= bound else j-1]-row)
                break
        power = np.array([1./x**2, 1./x, 1., x, x*x, x**3, x**4])
        integral = np.array([-1./x, math.log(x), x, x*x/2., x**3/3., x**4/4., x**5/5.])
        cp = self.r*(row[:, :7] @ power)
        h = self.r*(row[:, :7] @ integral + row[:, 8])
        return cp, h + (tv-x)*cp

    def modes(self, tv):
        cp, h = self.curve(tv)
        cvve = np.maximum(cp-self.cp0, 1.e-4*cp)
        cptr = cp-cvve
        return cptr, cvve, (h-self.hf) - (tv-TREF)*cptr

    def chemistry(self, n, t, tv):
        """Compact mass action in mol/cm^3, followed by conversion to kg/(m^3 s)."""
        a, b, theta, af, ab, fmin, fmax, bmin, bmax = self.rate.T
        tf = np.clip(tv*(t/tv)**af, fmin, fmax)
        tb = np.clip(tv*(t/tv)**ab, bmin, bmax)
        z = 10000./tb
        log_k = (self.fit_k*np.column_stack((1./z, np.ones(5), np.log(z), z, z*z))).sum(axis=1)
        kf = a*tf**b*np.exp(-theta/tf)
        kb = a*tb**b*np.exp(-theta/tb-log_k)
        c = n*.001
        m = self.eff[:3] @ c
        reactants = np.r_[c[:3]*m, c[0]*c[4], c[2]*c[4]]
        products = np.array([c[3]**2*m[0], c[4]**2*m[1], c[3]*c[4]*m[2], c[2]*c[3], c[1]*c[3]])
        return (kf*reactants-kb*products) @ prepare_air5.NU * self.mass * 1000.

    def frequency(self, n, t, p):
        """Molecular mole-fraction average of inverse (MW + Park) times."""
        molecular = n[:3].sum()
        if molecular == 0.:
            return 0.
        total = n.sum()
        theta = max(200., t)
        pair_rates = np.exp(18.42 - self.a_mw*(theta**(-1./3.)-self.b_mw))
        mw = 101325./(p*(pair_rates @ (n/total)))
        cross_section = 1.e-21*(50000./theta)**2
        park = 1.1412e-29*np.sqrt(self.mass[:3]/theta)/(total*cross_section)
        return (n[:3]/(mw+park)).sum()/molecular

    def state(self, rho, t, tv, frozen=False):
        """Return thermodynamics and unscaled local sources. Frozen disables chemistry only."""
        rho = np.asarray(rho, dtype=float)
        density = rho.sum()
        if (rho.shape != (5,) or not np.isfinite([density, t, tv]).all()
                or min(density, t, tv) <= 0. or rho.min() < 0.):
            raise ValueError('Expected nonnegative AIR-5 densities and positive density, T, Tv')
        return self._state(rho, t, tv, frozen)

    def _state(self, rho, t, tv, frozen):
        density = rho.sum()
        cptr, cvve, eve = self.modes(tv)
        h = self.hf + cptr*(t-TREF) + eve
        n = rho/self.mass
        p = t*RU*n.sum()
        rho_cv = rho @ (cptr-self.r)
        rho_cvve = rho @ cvve
        rho_eve = rho @ eve
        gamma = 1. + (rho @ self.r)/rho_cv
        w = np.zeros(5) if frozen else self.chemistry(n, t, tv)
        vt = self.frequency(n, t, p)*rho_cvve*(t-tv)
        chem = w[:3].sum()*rho_eve/density
        return dict(rho=rho, density=density, y=rho/density, t=t, tv=tv, p=p, gamma=gamma,
                    rhoE=rho @ h-p, rhoEve=rho_eve, rhoCvtr=rho_cv, rhoCvve=rho_cvve,
                    a=math.sqrt(gamma*p/density), vt=vt, chem=chem, w=w, h=h, eve=eve)

    def shock(self, t=1000., tv=None, p=2000., mach=5., y=AIR):
        """Frozen Rankine-Hugoniot jump. Each state includes local reacting source diagnostics."""
        y = np.asarray(y, dtype=float)
        if mach <= 1. or abs(y.sum()-1.) > 1.e-12:
            raise ValueError('Require supersonic inflow and mass fractions summing to one')
        tv = t if tv is None else tv
        up = self.state(y*p/(t*(y @ self.r)), t, tv)
        g = up['gamma']
        # Tv and composition are continuous across the jump, so cp_tr and
        # the offset in h remain constant. The nontrivial root is explicit.
        compression = (g+1.)/(g-1.+2./mach**2)
        pressure_ratio = 1.+2.*g*(mach**2-1.)/(g+1.)
        down = self.state(up['rho']*compression, t*pressure_ratio/compression, tv)
        up.update(u=mach*up['a'], mach=mach)
        u = up['u']/compression
        down.update(u=u, mach=u/down['a'])
        return up, down

    def bath(self, rho, t, tv, times, frozen=False, *, rtol=1.e-9, method='Radau'):
        """Constant-volume adiabatic reactor. Return samples at specified seconds."""
        initial = self.state(rho, t, tv, frozen)
        return self._integrate(initial, times, frozen, False, rtol, method)

    def relax(self, down, xs, frozen=False, *, rtol=1.e-9, method='Radau'):
        """Steady inviscid relaxation in metres. Use the speed along the test duct."""
        point = self.state(down['rho'], down['t'], down['tv'], frozen)
        if down['u'] <= 0. or math.isclose(down['u'], point['a']):
            raise ValueError('Require a positive nonsonic velocity')
        point.update(u=down['u'], mach=down['u']/point['a'])
        return self._integrate(point, xs, frozen, True, rtol, method)

    def _integrate(self, initial, grid, frozen, steady, rtol, method):
        """Advance Y and specific e_ve. Eliminate remaining variables by conservation.

        The reactor and shock tests use molecular mixtures with an invertible
        e_ve(Tv) on the physical branch. Do not use this global scalar inversion
        for near-atomic compositions with multiple roots.
        """
        from scipy.integrate import solve_ivp
        from scipy.optimize import brentq

        grid = np.asarray(grid, dtype=float)
        if (grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
                or grid[0] < 0. or np.any(np.diff(grid) <= 0.)):
            raise ValueError('Require strictly increasing nonnegative sample coordinates')
        density = initial['density']
        flux = density*initial['u'] if steady else density
        target = initial['rhoE']/density
        if steady:
            target += initial['p']/density + .5*initial['u']**2  # stagnation enthalpy
            momentum = initial['u'] + initial['p']/flux
        upper = 2.*max(20000., initial['t'], initial['tv'])

        def reconstruct(z, stage=False):
            # Implicit trial and error-estimate states can have signed trace
            # concentrations. Keep the smooth equations there without any
            # clipping. All reported states pass the physical input checks.
            evaluate = self._state if stage else self.state
            y, ev = z[:5], z[5]
            tv = brentq(lambda v: y @ self.modes(v)[2] - ev, 1., upper, xtol=1.e-10)
            cptr, _, eve = self.modes(tv)
            if not stage and abs(y @ eve-ev) > 1.e-10*max(1.e4, abs(ev)):
                raise ValueError('No Tv root at requested sample, check the polynomial breakpoints')
            cp = y @ cptr
            gas = y @ self.r
            remainder = target - ev - y @ self.hf + cp*TREF
            if not steady:
                return evaluate(density*y, remainder/(cp-gas), tv, frozen)
            # T=u*(momentum-u)/R. The inlet Mach number selects the root
            # of the energy quadratic. Rationalize the smaller one.
            b = momentum*cp/gas
            a = cp/gas-.5
            root = b+math.sqrt(b*b-4.*a*remainder)
            u = 2.*remainder/root if initial['mach'] < 1. else root/(2.*a)
            point = evaluate((flux/u)*y, u*(momentum-u)/gas, tv, frozen)
            return dict(point, u=u, mach=u/point['a'])

        def rhs(_, z):
            state = reconstruct(z, stage=True)
            return np.r_[state['w'], state['vt']+state['chem']]/flux

        key = 'x' if steady else 'time'
        start = np.r_[initial['y'], initial['rhoEve']/density]
        if grid[-1] == 0.:
            return [dict(initial, **{key: 0.})]
        atol = rtol*np.array([1.e-5]*5 + [1.e3])
        sol = solve_ivp(rhs, (0., grid[-1]), start, t_eval=grid, method=method, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return [dict(initial if x == 0. else reconstruct(z), **{key: x}) for x, z in zip(sol.t, sol.y.T)]


def conservation(model, states, steady):
    """Peak relative drift of mass, elemental amounts, energy and, in a duct, momentum."""
    rho = np.array([s['rho'] for s in states])
    mol = rho/model.mass
    conserved = {'mass': rho.sum(axis=1), 'N': mol @ [2, 0, 1, 1, 0],
                 'O': mol @ [0, 2, 1, 0, 1], 'energy': np.array([s['rhoE'] for s in states])}
    if steady:
        u = np.array([s['u'] for s in states])
        p = np.array([s['p'] for s in states])
        conserved['energy'] += p + .5*conserved['mass']*u*u
        conserved = {k: q*u for k, q in conserved.items()}
        conserved['momentum'] = conserved['mass']*u + p
    return {k: float(np.max(np.abs(q/q[0]-1. if q[0] else q))) for k, q in conserved.items()}


def check(model):
    """Check the frozen jump, both duct branches and constant-volume reacting flow."""
    up, down = model.shock(t=1200.)
    jump = conservation(model, [up, down], True)
    jump['vibrational'] = abs(up['rhoEve']*up['u']/(down['rhoEve']*down['u'])-1.)
    result = {'jump': jump}
    if not (up['mach'] > 1. > down['mach'] and down['p'] > up['p'] and max(jump.values()) < 1.e-11):
        raise ValueError(f'Frozen shock conservation failure: {jump}')
    duct = dict(down, u=math.hypot(down['u'], 4000.))
    tests = {
        'adiabatic': lambda method: model.bath(down['rho'], down['t'], down['tv'],
                                               np.linspace(0., 2.e-6, 21), method=method),
        'subsonic': lambda method: model.relax(down, np.linspace(0., .004, 21), method=method),
        'supersonic': lambda method: model.relax(duct, np.linspace(0., .03, 31), method=method),
    }
    for case, solve in tests.items():
        implicit, explicit = solve('Radau'), solve('DOP853')
        drift = conservation(model, implicit, case != 'adiabatic')
        errors = {k: max(abs(a[k]/b[k]-1.) for a, b in zip(implicit, explicit)) for k in ('t', 'tv', 'p')}
        errors['Y_abs'] = max(np.max(abs(a['y']-b['y'])) for a, b in zip(implicit, explicit))
        if not (max(drift.values()) < 1.e-10 and max(errors.values()) < 1.e-7
                and implicit[-1]['tv'] > down['tv'] and implicit[-1]['y'][4] > 0.):
            raise ValueError(f'{case} validation failed: {drift}, {errors}')
        result[case] = dict(drift=drift, Radau_vs_DOP853=errors)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('thermo', type=Path)
    parser.add_argument('mechanism', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(Model(args.thermo, args.mechanism)), indent=2, allow_nan=False))
