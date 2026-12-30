#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Independent AIR-5 TABLE_2T reference with 15 collider channels and 2 exchanges.

python3 oracle.py generate states.txt [--mechanism air5.mech]
python3 oracle.py compare air5.mech states.txt cpu.csv gpu.csv report.json
Use "-" in place of gpu.csv to check CPU data alone.

The reference uses the decimal input values directly. It does not call the
solver or depend on a GPU. This checks the equations for a supplied table,
not the physical accuracy of that table.
"""

import argparse
import csv
import json
import math
import random
from decimal import Decimal as D, localcontext
from pathlib import Path

SPECIES = ('N2', 'O2', 'NO', 'N', 'O')
# Atomic masses from CSU2TCLib.cpp, AIR-5 [kg/kmol].
N, O = D('14.0067'), D('15.9994')
MASS = (2*N, 2*O, N+O, N, O)
WEIGHTS = {'mass': MASS, 'N': (2, 0, 1, 1, 0), 'O': (0, 2, 1, 0, 1)}
# Repeated indices encode stoichiometric multiplicity.
REACTIONS = {
    'N2+M=2N+M': ((0,), (3, 3)),
    'O2+M=2O+M': ((1,), (4, 4)),
    'NO+M=N+O+M': ((2,), (3, 4)),
    'N2+O=NO+N': ((0, 4), (2, 3)),
    'NO+O=O2+N': ((2, 4), (1, 3)),
}
NU = [tuple(right.count(s) - left.count(s) for s in range(5)) for left, right in REACTIONS.values()]
LABELS = tuple(REACTIONS)
FIELDS = ('tf', 'tb', 'kf', 'kb', 'lnKc', 'cm', 'qf', 'qb', 'net')
SOURCES = tuple(f'w{s}' for s in range(5))
RATE_LIMIT = D('1e-10')
BALANCE_LIMIT = D('1e-12')
# Give FP64 subnormal results an absolute tolerance instead of dividing by zero.
TINY = D('1e-310')
PRECISION = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numbers(values):
    result = tuple(map(D, values))
    require(all(x.is_finite() and math.isfinite(float(x)) for x in result), f'Non-finite input {values}')
    return result


def read_table(path):
    rows = [line.partition('#')[0].split() for line in path.read_text().splitlines()]
    rows = [row for row in rows if row]
    require(len(rows) == 8 and rows[:2] == [['SU2_AIR5_TABLE_2T', '1'], ['UNITS', 'mol/cm3', 's', 'K']],
            f'{path} requires a version 1 AIR-5 table, mol/cm3 s K and five reaction rows')
    order = rows[2][1:]
    require(rows[2][0] == 'SPECIES' and sorted(order) == sorted(SPECIES), f'Invalid species in {path}')
    table = {}
    for row in rows[3:]:
        require(len(row) in (19, 21) and row[0] == 'REACTION' and row[1] in REACTIONS and row[1] not in table,
                f'Invalid or duplicate reaction {row}')
        values = numbers(row[2:])
        # Version 1 permits either a common temperature interval or one per direction.
        controls = values[:-10]
        if len(row) == 19:
            controls += controls[-2:]
        a, _, theta, af, ab, low, high, back_low, back_high = controls
        require(a > 0 and theta >= 0 and 0 <= af <= 1 and 0 <= ab <= 1
                and 0 < low < high and 0 < back_low < back_high,
                f'Invalid rate or temperature control for {row[1]}')
        efficiency = dict(zip(order, values[-10:-5]))
        require(min(efficiency.values()) >= 0 and any(efficiency.values()) == ('+M' in row[1]),
                f'Invalid collider efficiencies for {row[1]}')
        table[row[1]] = (controls, tuple(efficiency[s] for s in SPECIES), values[-5:])
    return [table[key] for key in REACTIONS]


def coefficients(reaction, t, tv):
    (a, b, theta, af, ab, low, high, back_low, back_high), _, (p, q, r, s, u) = reaction

    def control(alpha, minimum, maximum):
        return min(maximum, max(minimum, tv * (t/tv)**alpha))

    def rate(temp):
        return a * temp**b * (-theta/temp).exp()

    tf, tb = control(af, low, high), control(ab, back_low, back_high)
    z = 10000/tb
    log_k = p/z + q + r*z.ln() + z*(s + u*z)
    return tf, tb, rate(tf), rate(tb) * (-log_k).exp(), log_k


def reference(table, t, tv, rho):
    conc = [d/(1000*m) for d, m in zip(rho, MASS)]  # mol/cm^3
    omega, scale = [D(0)]*5, [D(0)]*5
    rates = []
    for rx, ((left, right), reaction) in enumerate(zip(REACTIONS.values(), table)):
        tf, tb, kf, kb, log_k = coefficients(reaction, t, tv)
        cm = qf = qb = D(0)
        # Include each collider explicitly on both sides of a dissociation.
        for collider, efficiency in enumerate(reaction[1] if rx < 3 else (D(1),)):
            extra = (collider,) if rx < 3 else ()
            cm += efficiency * (conc[collider] if extra else 1)
            forward = efficiency*kf * math.prod(conc[s] for s in left + extra)
            reverse = efficiency*kb * math.prod(conc[s] for s in right + extra)
            qf += forward
            qb += reverse
            for i, nu in enumerate(NU[rx]):
                factor = 1000*MASS[i]*nu
                omega[i] += factor*(forward - reverse)  # kg/(m^3 s)
                scale[i] += abs(factor)*(forward + reverse)
        rates.append(dict(zip(FIELDS, (tf, tb, kf, kb, log_k, cm, qf, qb, qf-qb))))
    return rates, omega, scale


def samples(table):
    mixed = (.53, .19, .07, .13, .08)
    yield 8000, 2000, mixed
    yield 8000, 8000, mixed
    limits = {1000., 50000.}
    for reaction in table:
        limits.update(map(float, reaction[0][-4:]))
    temps = {300, 800, 2000, 4000, 8000, 16000, 30000, 45000}
    for value in limits:
        temps.update((value*(1-1e-6), value, value*(1+1e-6)))
    for t in sorted(temps):
        for ratio in (.25, 1., 2.):
            yield t, t*ratio, mixed
    for s in range(5):
        yield 8000, 2000, [int(i == s) for i in range(5)]
        for trace in (0., 1e-35):
            yield 8000, 2000, [trace if i == s else d for i, d in enumerate(mixed)]
    yield 8000, 8000, (.77, .23, 0, 0, 0)
    rng = random.Random(72941)
    for exponent in range(13, 21):
        for multiplier in (.99, 1., 1.01):
            # Equal molar concentrations at the given particle number density [1/cm^3].
            c = multiplier*10**exponent / (5*6.02214076e23)
            yield 8000, 2000, [1000*c*float(m) for m in MASS]
    for _ in range(96):
        densities = [10**rng.uniform(-14, 1) for _ in range(5)]
        yield 10**rng.uniform(2.4, 4.8), 10**rng.uniform(2.4, 4.8), densities
    for (left, right), reaction in zip(REACTIONS.values(), table):
        # Detailed balance for each reaction separately. The collider cancels.
        t = D(8000)
        _, _, kf, kb, _ = coefficients(reaction, t, t)
        c = [D('1e-6')]*5
        i, j = right
        product = kf * math.prod(c[s] for s in left) / kb
        c[i] = product.sqrt() if i == j else product/c[j]
        yield t, t, [1000*m*x for m, x in zip(MASS, c)]


def generate(path, table):
    with path.open('w') as output:
        for index, (t, tv, rho) in enumerate(samples(table)):
            values = [float(v) for v in (t, tv, *rho)]
            require(all(math.isfinite(v) for v in values), 'Sample outside FP64 range')
            print(index, *(format(v, '.17g') for v in values), file=output)
    print(f'Generated {index+1} AIR-5 states in {path}')


def read_states(path):
    states = []
    for row in path.read_text().splitlines():
        values = row.split()
        require(len(values) == 8 and int(values[0]) == len(states), f'Invalid state {row}')
        t, tv, *rho = numbers(values[1:])
        require(t > 0 and tv > 0 and min(rho) >= 0, f'Invalid temperature or density in {row}')
        states.append((t, tv, rho))
    require(states, f'No states in {path}')
    return states


def read_csv(path, count):
    rows = {}
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        header = ('id', 'rx', *FIELDS, *SOURCES)
        require(tuple(next(reader, ())) == header, f'Unexpected columns in {path}')
        for row in reader:
            require(len(row) == len(header), f'Malformed row in {path} at line {reader.line_num}')
            key = (int(row[0]), int(row[1]))
            require(0 <= key[0] < count and 0 <= key[1] < 5 and key not in rows,
                    f'Duplicate or invalid (id,rx) {key} in {path}')
            rows[key] = dict(zip(header[2:], numbers(row[2:])))
    require(len(rows) == 5*count, f'Missing reaction rows in {path}')
    for index in range(count):
        for rx in range(1, 5):
            require(all(rows[index, rx][f] == rows[index, 0][f] for f in SOURCES),
                    f'Inconsistent repeated source vector in {path} at state {index}, rx {rx}')
    return rows


def balances(omega, rates):
    # Normalize by the absolute contributions before summing reactions or species.
    for label, weights in WEIGHTS.items():
        residual = sum(w*x/(1000*m) for x, m, w in zip(omega, MASS, weights))
        scale = sum(abs(w*v*r['net']) for r, nu in zip(rates, NU) for w, v in zip(weights, nu))
        yield label, residual, scale


def compare(args):
    table = read_table(args.mechanism)
    states = read_states(args.states)
    data = {'cpu': read_csv(args.cpu, len(states))}
    pairs = [('cpu', 'oracle')]
    if str(args.gpu) != '-':
        data['gpu'] = read_csv(args.gpu, len(states))
        pairs.extend((('gpu', 'oracle'), ('gpu', 'cpu')))
    maxima, per_rx = {}, {key: {} for key in REACTIONS}
    balanced = {key: [] for key in REACTIONS}
    failures = 0

    def check(group, field, actual, expected, scale, tol, rx=None):
        nonlocal failures
        diff = abs(actual - expected)
        error = diff/max(TINY, scale)
        if error >= tol:
            failures += 1
        entry = maxima.setdefault(group, {})
        if field not in entry or error > entry[field]['error']:
            entry[field] = dict(error=error, id=index, rx=rx, actual=actual, expected=expected, scale=scale)
        if rx is not None:
            summary = per_rx[LABELS[rx]].setdefault(group, {})
            summary[field] = max(error, summary.get(field, 0))

    for index, state in enumerate(states):
        reference_rates, reference_w, scale_w = reference(table, *state)
        for key, rate in zip(REACTIONS, reference_rates):
            if abs(rate['net']) < RATE_LIMIT*(rate['qf'] + rate['qb']):
                balanced[key].append(index)
        values = {'oracle': (reference_rates, reference_w)}
        for key, rows in data.items():
            values[key] = ([rows[index, i] for i in range(5)], [rows[index, 0][s] for s in SOURCES])
        for key, (rates, omega) in values.items():
            for label, residual, scale in balances(omega, rates):
                check(key+'_conservation', label, residual, D(0), scale, BALANCE_LIMIT)
        for a, b in pairs:
            group = a+'_vs_'+b
            rates_a, wa = values[a]
            rates_b, wb = values[b]
            for rx, ref in enumerate(reference_rates):
                for f in FIELDS:
                    scale = abs(ref[f])
                    if f == 'net':
                        scale = ref['qf'] + ref['qb']
                    elif f == 'lnKc':
                        scale = max(D(1), scale)
                    check(group, f, rates_a[rx][f], rates_b[rx][f], scale, RATE_LIMIT, rx)
            for i, s in enumerate(SPECIES):
                check(group, 'omega_'+s, wa[i], wb[i], scale_w[i], RATE_LIMIT)

    worst = {key: max(d['error'] for d in fields.values()) for key, fields in maxima.items()}
    print(' '.join(f'{k}={float(v):.4e}' for k, v in worst.items()), f'failures={failures}')
    return dict(passed=failures == 0, failures=failures, states=len(states), reactions=len(table),
                expanded_channels=17, precision=PRECISION, limit=RATE_LIMIT, conservation_limit=BALANCE_LIMIT,
                backends=list(data), detailed_balance_state_ids=balanced,
                normalization={'default': 'abs(reference)', 'lnKc': 'max(1, abs(lnKc))',
                               'net': 'qf+qb', 'omega': '1000*Ms*sum(abs(nu)*(qf+qb))',
                               'conservation': 'sum(abs(weight*nu*net)) in molar units', 'floor': TINY},
                worst=worst, maxima=maxima, per_reaction=per_rx)


def json_number(value):
    # Even a finite CSV entry may yield an error beyond FP64 when the reference is zero.
    result = float(value)
    return result if math.isfinite(result) else str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    gen = commands.add_parser('generate')
    gen.add_argument('states', type=Path)
    gen.add_argument('--mechanism', type=Path, help='also test table limits and single-reaction detailed balance')
    comp = commands.add_parser('compare')
    for name in ('mechanism', 'states', 'cpu', 'gpu', 'report'):
        comp.add_argument(name, type=Path)
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = PRECISION
        if args.action == 'generate':
            generate(args.states, read_table(args.mechanism) if args.mechanism else [])
            return 0
        try:
            report = compare(args)
        except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
            report = {'passed': False, 'error': str(exc)}
            print(exc)
        args.report.write_text(json.dumps(report, default=json_number, allow_nan=False, indent=2) + '\n')
        return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
