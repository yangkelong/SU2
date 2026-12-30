#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Check AIR-5 thermal_points against independently evaluated two-temperature states.

python3 check_thermal_points.py species_thermo_data air5.mech air5.thermo ./thermal_points out

The default runs on CPU only. To also check CUDA, select one visible device
by UUID and supply --pci with its PCI address. Requires NumPy and SciPy.
The point tests sample Python trajectories. They do not time-step the CFD solver.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from thermal_reference import Model


SCALAR = ('t', 'tv', 'p', 'rhoE', 'rhoEve', 'rhoCvtr', 'rhoCvve', 'a', 'vt', 'chem')
VECTORS = ('w', 'h', 'eve')
FIELDS = (*SCALAR, *(f'{key}{i}' for key in VECTORS for i in range(5)))
HEADER = ','.join(('id', 'frozen', 'recovered', *FIELDS))
LIMIT = 1.e-10
INVERSION_LIMIT = 1.e-8


def samples(model):
    """Case, T, Tv, Tv guess and partial densities. Every point runs both chemistry modes."""
    mixed = np.array([.53, .19, .07, .13, .08]) * .02
    for bound in (200., 990., 1000., 1010., 5940., 6000., 6060., 20000.):
        for delta in (-1.e-4, 0., 1.e-4):
            # Multiple roots can coexist at a segment jump. Approach each from its own side.
            tv = bound + delta
            yield 'fit', 8000., tv, tv - 1.e-5, mixed
    for t, tv in ((100., 350.), (200., 350.), (298.16, 298.16), (300., 7500.),
                  (4000., 4000.), (8000., 2000.), (20000., 300.), (55000., 35000.)):
        yield 'two_temperature', t, tv, .85*tv, mixed
    for rho in np.eye(5)*.01:
        yield 'pure_species', 6500., 9000., 8500., rho
    # The N curve has multiple inverse branches here and permits negative mode energies.
    for tv in (1200., 1400.):
        yield 'nitrogen_branch', 8000., tv, tv + .1, (0., 0., 0., .01, 0.)
    yield 'atomic', 9500., 10000., 9250., (0., 0., 0., .01, .005)
    yield 'trace', 9500., 10000., 9250., (1.e-30, 2.e-30, 1.e-30, .01, .005)

    up, down = model.shock(t=1200.)
    yield 'inflow', up['t'], up['tv'], 1000., up['rho']
    yield 'shock', down['t'], down['tv'], 1000., down['rho']
    trajectories = {
        'bath': model.bath(down['rho'], down['t'], down['tv'], np.linspace(0., 2.e-6, 11)),
        'duct': model.relax(down, np.linspace(0., .004, 11)),
    }
    for case, path in trajectories.items():
        for old, state in zip(path, path[1:]):
            yield case, state['t'], state['tv'], old['tv'], state['rho']


def generate(model, out):
    labels, reference, density = [], [], []
    with (out / 'states.txt').open('x') as stream:
        for i, (case, t, tv, seed, rho) in enumerate(samples(model)):
            labels.append(case)
            print(i, *(format(v, '.17g') for v in (t, tv, seed, *rho)), file=stream)
            for frozen in (False, True):
                s = model.state(rho, t, tv, frozen=frozen)
                density.append(s['density'])
                reference.append([i, int(frozen), 1, *(s[k] for k in SCALAR), *(v for k in VECTORS for v in s[k])])
    data = np.asarray(reference)
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite reference')
    np.savetxt(out / 'reference.csv', data, fmt='%.17g', delimiter=',', header=HEADER, comments='')
    return labels, data, np.asarray(density)


def read_result(path, ref):
    with path.open() as stream:
        if stream.readline().strip() != HEADER:
            raise ValueError(f'Unexpected columns in {path}')
        data = np.loadtxt(stream, delimiter=',', ndmin=2)
    if data.shape != ref.shape or not np.array_equal(data[:, :2], ref[:, :2]) or not np.isfinite(data).all():
        raise ValueError(f'Missing, invalid or nonfinite rows in {path}')
    return data


def compare(data, labels, density):
    ref = data['reference']
    # Near the energy datum use a 1e-6 J/kg absolute tolerance, converted to
    # density or source units where needed. Frozen chemistry must be exactly zero.
    floors = {'rhoE': density*1.e4, 'rhoEve': density*1.e4,
              'chem': np.abs(ref[:, 3+len(SCALAR):3+len(SCALAR)+3]).sum(axis=1)*1.e4}
    floors.update({k: 1.e4 for k in FIELDS if k.startswith(('h', 'eve'))})
    report = dict(states=len(labels), cases=Counter(labels), rows_per_backend=len(ref),
                  relative_limit=LIMIT, inversion_limit=INVERSION_LIMIT, failures=0, maxima={},
                  energy_floor_J_per_kg=1.e4, inversion_failures={}, frozen_failures={})
    for backend, rows in data.items():
        if backend == 'reference':
            continue
        bad = rows[rows[:, 2] != 1., :2].astype(int).tolist()
        report['inversion_failures'][backend] = bad
        indices = [3+FIELDS.index(k) for k in ('chem', 'w0', 'w1', 'w2', 'w3', 'w4')]
        nonzero = np.flatnonzero(np.any(rows[1::2, indices] != 0., axis=1)).tolist()
        report['frozen_failures'][backend] = nonzero
        report['failures'] += len(bad) + len(nonzero)

    pairs = [('cpu', 'reference')]
    if 'gpu' in data:
        pairs += [('gpu', 'reference'), ('gpu', 'cpu')]
    for a, b in pairs:
        worst = {}
        for col, key in enumerate(FIELDS, start=3):
            scale = np.maximum(np.abs(ref[:, col]), floors.get(key, 0.))
            error = np.abs(data[a][:, col]-data[b][:, col])/np.maximum(scale, 1.e-300)
            limit = INVERSION_LIMIT if key in ('t', 'tv') else LIMIT
            report['failures'] += int(np.count_nonzero(error > limit))
            j = int(error.argmax())
            worst[key] = dict(error=error[j], id=j//2, case=labels[j//2], frozen=bool(j % 2),
                              actual=data[a][j, col], expected=data[b][j, col], scale=scale[j])
        report['maxima'][f'{a}_vs_{b}'] = worst
        print(f'{a} vs {b}  T={worst["t"]["error"]:.3e}  Tv={worst["tv"]["error"]:.3e}'
              f'  other={max(worst[f]["error"] for f in FIELDS[2:]):.3e}')
    report['passed'] = report['failures'] == 0
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('species_thermo_data', 'mechanism', 'thermo', 'binary', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--pci', help='Expected PCI address, e.g. 0000:01:00.0')
    args = parser.parse_args()
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if args.pci is not None:
        if not re.fullmatch(r'GPU-[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}', device, re.I):
            parser.error('Set CUDA_VISIBLE_DEVICES to a single GPU UUID')
        if not re.fullmatch(r'(?:0000)?[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]', args.pci, re.I):
            parser.error('Expected a PCI bus address such as 0000:01:00.0')
    args.out.mkdir(parents=True)
    model = Model(args.species_thermo_data, args.mechanism)
    labels, ref, density = generate(model, args.out)
    command = [args.binary.resolve(), args.mechanism, args.thermo, args.out / 'states.txt', args.out / 'cpu.csv']
    if args.pci:
        command += [args.out / 'gpu.csv', args.pci[-12:].upper()]
    subprocess.run(command, check=True)
    data = {'reference': ref, 'cpu': read_result(args.out / 'cpu.csv', ref)}
    if args.pci:
        data['gpu'] = read_result(args.out / 'gpu.csv', ref)
    report = compare(data, labels, density)
    report.update(pci=args.pci, device=device if args.pci else None,
                  sha256={k: sha256(getattr(args, k).read_bytes()).hexdigest()
                          for k in ('species_thermo_data', 'mechanism', 'thermo', 'binary')})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('PASS' if report['passed'] else 'FAIL', len(labels), 'states x 2 chemistry modes,',
          report['failures'], 'failures')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
