#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Build a local TABLE_2T input from user-supplied kinetic and thermodynamic data.

Only the five neutral reversible reactions and the three-range format used
by the 12.7 air dataset are supported. No data or third-party library required
by the converter is bundled with SU2. Keep derived tables with the input data.
"""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import re

import numpy as np

SPECIES = ('N2', 'O2', 'NO', 'N', 'O')
NAMES = ('N2+M=2N+M', 'O2+M=2O+M', 'NO+M=N+O+M', 'N2+O=NO+N', 'NO+O=O2+N')
NU = np.array([[-1, 0, 0, 2, 0], [0, -1, 0, 0, 2], [0, 0, -1, 1, 1],
               [-1, 0, 1, 1, -1], [0, 1, -1, 1, -1]])
TGRID = np.array([1000., 2000., 4000., 8000., 16000.])


def lines(path):
    return [s.split('!')[0].strip() for s in path.read_text(encoding='latin1').splitlines()]


def check(test, reason):
    if not test:
        raise ValueError(reason)


def thermodynamics(path):
    """Extract the dimensionless polynomial coefficients and enthalpy/entropy constants."""
    data = lines(path)
    tables = {}
    for name in SPECIES:
        check(data.count(name) == 1, f'Expected exactly one record for {name}')
        i = data.index(name)
        check(data[i+1].lower() == '&species_properties', f'Invalid properties for {name}')
        start = data.index('/', i+2)+1
        check(int(data[start]) == 3, f'Expected three thermal ranges for {name}')
        rows = []
        for k in range(3):
            j = start+1+3*k
            v = [float(s) for s in ' '.join(data[j:j+3]).split()]
            check(len(v) == 12 and all(map(math.isfinite, v)) and v[10] < v[11] and v[7] == 0.,
                  f'Invalid thermal interval for {name}')
            check(not rows or rows[-1][-1] == v[10], f'Non-contiguous intervals for {name}')
            rows.append(v)
        tables[name] = rows
    return tables


def gibbs(rows, t):
    # Dimensionless h/(RT) - s/R. The lower range owns an exact breakpoint.
    fits = [row for row in rows if row[10] < t <= row[11]]
    check(len(fits) == 1, f'Missing polynomial at {t} K')
    row = fits[0]
    check(all(t == b or abs(t-b) > .01*b for b in row[10:]), 'A fit node would require blending')
    h = row[8]/t
    s = row[9]
    for power, a in enumerate(row[:7], -2):
        h += a*(math.log(t)/t if power == -1 else t**power/(power+1))
        s += a*(math.log(t) if power == 0 else t**power/power)
    return h-s


def fit(tables):
    g = np.array([[gibbs(tables[s], t) for s in SPECIES] for t in TGRID])
    logkc = -g @ NU.T - np.outer(np.log(8.3143*TGRID/0.10133), NU.sum(axis=1))
    z = 10000./TGRID
    mat = np.column_stack((1/z, np.ones_like(z), np.log(z), z, z*z))
    coefs = np.linalg.solve(mat, logkc).T
    error = abs(mat @ coefs.T-logkc).max()
    check(error < 1e-10, 'Equilibrium fit failed')
    check(np.allclose(coefs[3:], [coefs[0]-coefs[2], coefs[2]-coefs[1]], atol=1e-10, rtol=0),
          'Inconsistent exchange and dissociation constants')
    print(f'Maximum fit-node error in ln(Kc) = {error:.3e}')
    return coefs


def forward_data(path):
    rows = lines(path)
    selected = {}
    for line, name in enumerate(rows):
        key = ''.join(name.split()).replace('<=>', '=')
        if key not in NAMES:
            continue
        check('<=>' in name and key not in selected, f'Invalid or duplicate reaction {name}')
        a, b, theta = map(float, rows[line+1].split())
        opts = {}
        for entry in rows[line+2:]:
            if not entry or '<=>' in entry:
                break
            field, value = map(str.strip, entry.split('='))
            check(field not in opts and re.fullmatch(r'[A-Za-z][\w+-]*', field), f'Invalid option {entry}')
            check(field in {'teff1', 'exp1', 'teff2', 't_eff_min', 't_eff_max'} or
                  re.fullmatch(r'[A-Z][A-Za-z0-9]*[+-]?|e-', field), f'Unknown option {entry}')
            opts[field] = float(value)
        diss = NAMES.index(key) < 3
        check(opts.get('teff1', 1) == (2 if diss else 1) and opts.get('teff2', 1) == 1,
              f'Unsupported temperature selector for {key}')
        af = opts['exp1'] if diss else 1.
        lo, hi = opts.get('t_eff_min', 1000.), opts.get('t_eff_max', 50000.)
        # The forward Arrhenius maximum can be below the reverse temperature ceiling.
        fhi = min(hi, -theta/b) if b < 0 else hi
        check(0 < lo < fhi <= hi and a > 0 and theta > 0, f'Invalid temperature limits for {key}')
        eff = [opts.get(s, 1.) if diss else 0. for s in SPECIES]
        selected[key] = [a, b, theta, af, 1., lo, fhi, lo, hi, *eff]
    check(set(selected) == set(NAMES), 'Missing one or more neutral air reactions')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kinetics', type=Path)
    parser.add_argument('thermo', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = forward_data(args.kinetics)
    coefficients = fit(thermodynamics(args.thermo))
    # Never overwrite an existing input or output.
    with args.output.open('x') as out:
        for src in (args.kinetics, args.thermo):
            print('#', src.name, 'SHA256', sha256(src.read_bytes()).hexdigest(), file=out)
        print('SU2_AIR5_TABLE_2T 1\nUNITS mol/cm3 s K\nSPECIES', *SPECIES, file=out)
        for i, name in enumerate(NAMES):
            values = data[name] + list(coefficients[i])
            print('REACTION', name, *(format(v, '.17g') for v in values), file=out)


if __name__ == '__main__':
    main()
