#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Build a local AIR-5 two-temperature table from user-supplied species_thermo_data.

Keep the resulting coefficients with the input data. The converter only
supports neutral, monatomic and diatomic air in the three-range format.
"""
import argparse
from hashlib import sha256
import math
from pathlib import Path

from prepare_air5 import SPECIES, check, lines, thermodynamics


BOUNDS = (200., 1000., 6000., 20000.)


def properties(data, name):
    """Read one assignment per line from an already identified neutral species."""
    start = data.index(name) + 2
    values = {}
    for entry in data[start:data.index('/', start)]:
        if not entry:
            continue
        key, sep, value = entry.lower().partition('=')
        key = key.strip()
        check(sep and key in ('mol_wt', 'alantel', 'cprt0', 'siga', 'elec_impct_ion', 'disoc_ener')
              and key not in values, f'Unknown or repeated property for {name}: {entry}')
        if key == 'siga':
            # Electron collision cross sections do not enter the neutral model.
            values[key] = None
            continue
        values[key] = float(value.strip().removesuffix(',').replace('d', 'e'))
        check(math.isfinite(values[key]), f'Invalid {key} for {name}')

    molecule = name in SPECIES[:3]
    mass = values.get('mol_wt', 0.)
    a = values.get('alantel', 0.)
    check(mass > 0., f'Expected positive mol_wt in kg/kmol for {name}')
    check(a > 0. if molecule else a == 0., f'Invalid or missing alantel for {name}')
    cp = values.get('cprt0', 0.)
    check(cp < 1. or cp == (3.5 if molecule else 2.5), f'Unsupported cprt0 for {name}')
    return mass, a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('thermo', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    tables = thermodynamics(args.thermo)
    data = lines(args.thermo)
    props = {s: properties(data, s) for s in SPECIES}
    n, o = props['N'][0], props['O'][0]
    for s, expected in zip(SPECIES[:3], (2*n, 2*o, n+o)):
        check(math.isclose(props[s][0], expected, rel_tol=1.e-12), f'Inconsistent molar mass for {s}')

    records = ['SU2_AIR5_THERMO_2T 1', 'UNITS kg/kmol K']
    for name in SPECIES:
        mass, a = props[name]
        records.append(f'SPECIES {name} {mass:.17g} {a:.17g}')
        for k, row in enumerate(tables[name]):
            check(tuple(row[10:]) == BOUNDS[k:k+2], f'Unsupported temperature range for {name}')
            records.append('RANGE ' + ' '.join(format(x, '.17g') for x in row[10:] + row[:10]))

    digest = sha256(args.thermo.read_bytes()).hexdigest()
    with args.output.open('x', encoding='ascii') as out:
        print('# species_thermo_data SHA256', digest, file=out)
        print(*records, sep='\n', file=out)


if __name__ == '__main__':
    main()
