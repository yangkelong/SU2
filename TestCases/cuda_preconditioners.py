#!/usr/bin/env python3
"""Time fixed-step MPI CUDA_FLOW preconditioners and verify the actual backend and true residuals."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from cuda_extended_regression import options
from su2_gpu_rank import visible_devices

LU_SGS = {'multicolor': 'MULTICOLOR', 'level': 'LEVEL', 'line': 'LINE', 'tri': 'JACOBI', 'ras': 'RAS'}
METHODS = ('jacobi', 'ilu', 'amg', *LU_SGS)
GRIDS = {'mini': (17, 13, 11), 'plane': (17, 13, 1), '1M': (125, 100, 80), '10M': (250, 200, 200)}


LINEAR_FIELDS = (('', 'Linear_Solver_Iterations', 'LinSolRes'), ('_turb', 'LinSolIterTurb', 'LinSolResTurb'))


def select_devices(ids, count, environ):
    """Resolve logical ordinals only within a caller's allocation, including UUID masks."""
    visible = visible_devices(environ)
    if count < 1 or (ids and len(ids) < count):
        raise ValueError('Specify one GPU per requested device')
    requested = ids[:count] if ids else list(map(str, range(count)))
    if visible is not None:
        # CUDA stops enumerating at an invalid entry. Do not expose the suffix of a disabled mask.
        if any(not (item.isdecimal() or item.startswith(('GPU-', 'MIG-'))) for item in visible):
            raise ValueError('Invalid or disabled CUDA_VISIBLE_DEVICES')
        if any(not item.isdecimal() or int(item) >= len(visible) for item in requested):
            raise ValueError('--ids must be logical positions within CUDA_VISIBLE_DEVICES')
        requested = [visible[int(item)] for item in requested]
    elif any(not (item.isdecimal() or item.startswith(('GPU-', 'MIG-'))) or ',' in item for item in requested):
        raise ValueError('Invalid GPU index or UUID')
    if len(set(requested)) != count:
        raise ValueError('GPU IDs must be distinct')
    return requested


def read_history(path, family):
    required = {'Inner_Iter', 'FlowIterTime(s)', 'rms[Rho]', 'CL', 'CD'}
    for suffix, it, res in LINEAR_FIELDS:
        if not suffix or family != 'euler':
            required.update((it, res))
    rows = []
    with path.open() as fp:
        reader = csv.reader(fp, skipinitialspace=True)
        columns = [x.strip() for x in next(reader, [])]
        if len(set(columns)) != len(columns) or not required.issubset(columns):
            raise ValueError(f'Duplicate or missing columns {sorted(required.difference(columns))} in {path}')
        for values in reader:
            if not values:
                continue
            row = dict(zip(columns, map(float, values)))
            if len(values) != len(columns) or row['Inner_Iter'] != len(rows) or row['FlowIterTime(s)'] <= 0:
                raise ValueError('Missing iteration data in ' + str(path))
            for key, value in row.items():
                # log10(0) is -inf. Only the two log linear residuals admit this exact zero.
                if not math.isfinite(value) and not (key in ('LinSolRes', 'LinSolResTurb') and value == -math.inf):
                    raise ValueError(f'Non-finite {key} in {path}')
            rows.append(row)
    if not rows:
        raise ValueError('Empty history in ' + str(path))
    return rows


def metrics(rows, tol, target, hold=20):
    """Time first crossing and completion of a consecutive window, counting from the first outer step."""
    seconds = 0.0
    streak = 0
    reached = dict(hit_step=None, hit_seconds=None, sustained_step=None, sustained_seconds=None)
    start = rows[0]['rms[Rho]']
    for i, row in enumerate(rows):
        seconds += row['FlowIterTime(s)']
        streak = streak + 1 if start - row['rms[Rho]'] >= target else 0
        if streak and reached['hit_step'] is None:
            reached.update(hit_step=i + 1, hit_seconds=seconds)
        if streak == hold and reached['sustained_step'] is None:
            reached.update(sustained_step=i + 1, sustained_seconds=seconds)
    result = dict(seconds=seconds, steps=len(rows), hold=hold, ending_streak=streak,
                  drop=start - rows[-1]['rms[Rho]'],
                  rms0=start, rms_end=rows[-1]['rms[Rho]'], CL=rows[-1]['CL'], CD=rows[-1]['CD'], **reached)
    for suffix, it, res in LINEAR_FIELDS:
        if it not in rows[0]:
            continue
        errors = [10 ** row[res] for row in rows]
        result['mean_it' + suffix] = sum(row[it] for row in rows) / len(rows)
        result['max_res' + suffix] = max(errors)
        result['last_res' + suffix] = errors[-1]
        result['miss' + suffix] = sum(e > tol for e in errors)
    return result


def run(args, family, grid, method, n):
    dims = GRIDS[grid]
    out = args.directory.resolve() / grid / family / method / str(n)
    out.mkdir(exist_ok=False, parents=True)
    config = options('euler_box' if family == 'euler' else 'rans_' + family + '_box')
    config.update(MESH_BOX_SIZE=str(dims), ITER=args.steps, CONV_STARTITER=args.steps + 1,
                  OUTPUT_FILES='(NONE)', OUTPUT_PRECISION=15, CFL_NUMBER=args.cfl, CFL_ADAPT='NO',
                  HISTORY_OUTPUT='(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,LINSOL)',
                  HISTORY_WRT_FREQ_INNER=1, SCREEN_WRT_FREQ_INNER=5,
                  LINEAR_SOLVER=args.solver_kind, LINEAR_SOLVER_ITER=args.budget,
                  LINEAR_SOLVER_RESTART_FREQUENCY=args.window, LINEAR_SOLVER_ERROR=args.tol,
                  LINEAR_SOLVER_PREC={'ilu':'ILU','amg':'JACOBI','jacobi':'JACOBI'}.get(method,'LU_SGS'))
    config['TIME_DISCRE_FLOW'] = 'EULER_IMPLICIT'
    if family != 'euler':
        config['TIME_DISCRE_TURB'] = 'EULER_IMPLICIT'
    if grid == 'plane':
        config.pop('SIDESLIP_ANGLE', None)
        config.pop('MARKER_SYM', None)
        config.update(MESH_FORMAT='RECTANGLE', MARKER_MONITORING='(y_minus)', MARKER_PLOTTING='(y_minus)',
                      MARKER_FAR='(x_minus, x_plus, y_plus)')
        if family == 'euler':
            config['MARKER_EULER'] = '(y_minus)'
        else:
            config['MARKER_HEATFLUX'] = '(y_minus,0)'
    if method == 'ilu':
        config['LINEAR_SOLVER_ILU_FILL_IN'] = 0
    (out/'run.cfg').write_text(''.join(f'{k}= {v}\n' for k, v in config.items()))
    env = {k:v for k,v in os.environ.items() if not k.startswith('SU2_CUDA_')}
    if 'CUDA_VISIBLE_DEVICES' not in env:
        env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    env.update(CUDA_VISIBLE_DEVICES=','.join(args.devices[:n]),
               SU2_CUDA_GPUS=str(n if args.local else 1), SU2_CUDA_COMM=args.transport,
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SU2_CUDA_TRUE_RESIDUAL='1')
    if args.weights:
        env['SU2_CUDA_RANK_WEIGHTS'] = ','.join(args.weights)
    if method == 'amg':
        env['SU2_CUDA_AMGX'] = 'AMG'
        env.update(SU2_CUDA_AMGX_COMM=args.amgx_comm, SU2_CUDA_AMGX_SELECTOR=args.amgx_selector,
                   SU2_CUDA_AMGX_PROFILE=args.amgx_profile)
    if method in LU_SGS:
        env['SU2_CUDA_LU_SGS'] = LU_SGS[method]
    if method == 'tri':
        env['SU2_CUDA_LU_SGS_SWEEPS'] = str(args.tri_sweeps)
    if method == 'ras':
        env['SU2_CUDA_RAS_DOMAINS'] = str(args.ras_domains)
    cmd = [str(args.solver.resolve()), '-t', '1', 'run.cfg']
    if args.local:
        cmd = ['taskset', '-c', args.cpus[0]] + cmd
    else:
        cmd = [args.mpiexec, '-n', str(n), sys.executable, '-B', str(Path(__file__).with_name('su2_gpu_rank.py').resolve()),
               '--cpus', ','.join(args.cpus[:n]), '--gpus', ','.join(map(str,range(n))), '--'] + cmd
    settings = {k:v for k,v in env.items() if k.startswith(('OMP_', 'CUDA_', 'SU2_CUDA_'))}
    meta = dict(family=family, grid=grid, dims=dims, points=math.prod(dims), cells=math.prod(x-1 for x in dims if x>1),
                method=method, ranks=1 if args.local else n, gpus=n, command=cmd, env=settings, target=args.target, hold=args.hold, tol=args.tol)
    (out/'command.json').write_text(json.dumps(meta, indent=2))
    print(time.strftime('%T'), grid, family, method, n, flush=True)
    with (out/'log').open('w') as log:
        status = subprocess.call(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    (out/'status').write_text(str(status))
    log = (out/'log').read_text(errors='replace')
    if status:
        raise RuntimeError(f'Exit {status} at {out}\n{log[-500:]}')
    model = 'Euler' if family == 'euler' else 'RANS-' + family.upper()
    required = ['CUDA resident ' + model + ' (', 'CUDA true linear residual check enabled',
                f'{meta["points"]} points', 'implicit ' + args.solver_kind + '/']
    if args.weights:
        required.append('CUDA ParMETIS target fractions:')
    if n > 1:
        required.append(('CUDA partitions: ' if args.local else 'CUDA MPI partitions: ') + str(n))
        if not args.local:
            required.append('transport ' + args.transport)
    if method == 'amg':
        required.append('CUDA AmgX flow FGMRES/AMG')
        required.append(f'CUDA AmgX {args.amgx_profile}: {args.amgx_selector},')
        if n > 1 and not re.search(r'CUDA AmgX communicator ' + args.amgx_comm + r'\b', log):
            raise RuntimeError(f'Expected AmgX communicator {args.amgx_comm} at {out}')
        if family != 'euler':
            required.append('AmgX ' + family.upper() + ' turbulence FGMRES/AMG')
    elif method in LU_SGS:
        required.append(f'LU-SGS({LU_SGS[method]})')
        if method == 'tri':
            required.append(f'sweeps per triangle {args.tri_sweeps}')
        if method == 'ras':
            pattern = rf'subdomains {args.ras_domains}, overlap layers 1, repeated points ([1-9][0-9]*)'
            if not re.search(pattern, log):
                raise RuntimeError(f'RAS did not report the requested subdomains with nonempty overlap at {out}')
    else:
        required.append({'jacobi': '/Jacobi', 'ilu': 'ILU(0)'}[method])
    for marker in required:
        if marker not in log:
            raise RuntimeError('Backend marker missing ' + marker + ' at ' + str(out))
    rows = read_history(out/'history.csv', family)
    if len(rows) != args.steps:
        raise ValueError('Incomplete run ' + str(out))
    data = metrics(rows, args.tol, args.target, args.hold)
    (out/'metrics.json').write_text(json.dumps(data, indent=2))
    print('iter %.4fs, drop %.3f, hit %s, sustained %s, mean inner %.2f, misses %d, max %.3g' %
          (data['seconds'],data['drop'],data['hit_step'],data['sustained_step'],
           data['mean_it'],data['miss'],data['max_res']),flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('solver',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('--mpiexec',default='mpiexec')
    p.add_argument('--local',action='store_true',help='Single-process native CUDA path for regression')
    p.add_argument('--ids', nargs='+', help='Logical GPU positions inside an existing mask, otherwise IDs or UUIDs')
    p.add_argument('--cpus',nargs='+',default=list('0123'))
    profile = p.add_mutually_exclusive_group()
    profile.add_argument('--amgx-compact', dest='amgx_profile', action='store_const', const='COMPACT')
    profile.add_argument('--amgx-profile', choices=['DEFAULT', 'COMPACT'])
    p.add_argument('--amgx-comm', choices=['MPI', 'MPI_DIRECT'])
    p.add_argument('--amgx-selector', choices=['SIZE_2', 'SIZE_4', 'SIZE_8'])
    p.add_argument('--weights', nargs='+', help='Positive ParMETIS capacity weights in MPI rank order')
    p.add_argument('--transport',choices=['NCCL','MPI_DIRECT'],default='MPI_DIRECT')
    p.add_argument('--families',nargs='+',choices=['euler','sa','sst'],default=['euler','sst'])
    p.add_argument('--grids',nargs='+',choices=GRIDS,default=['1M','10M'])
    p.add_argument('--methods',nargs='+',choices=METHODS)
    p.add_argument('--tri-sweeps', type=int, default=3, help='Jacobi updates for each triangle (tri)')
    p.add_argument('--ras-domains', type=int, default=4, help='Logical subdomains per GPU partition (ras)')
    p.add_argument('--counts',type=int,nargs='+',default=[1,2,4])
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--target',type=float,default=.5,help='log10 density RMS decrease')
    p.add_argument('--hold', type=int, default=20, help='Consecutive steps required at or below the density target')
    p.add_argument('--budget',type=int,default=8)
    p.add_argument('--window',type=int,default=4)
    p.add_argument('--cfl',type=float,default=2.)
    p.add_argument('--tol',type=float,default=1e-3)
    p.add_argument('--solver-kind',choices=['FGMRES','RESTARTED_FGMRES'],default='RESTARTED_FGMRES')
    args = p.parse_args(argv)
    if min(args.counts) < 1 or args.steps < 1:
        p.error('GPU counts and steps must be positive')
    if args.hold < 1 or not math.isfinite(args.target) or args.target <= 0:
        p.error('The consecutive window and density RMS decrease must be positive')
    if not 1 <= args.tri_sweeps <= 64 or not 2 <= args.ras_domains <= 64:
        p.error('Expected 1-64 Jacobi sweeps and 2-64 RAS subdomains')
    count = max(args.counts)
    if args.local and count > 1 and args.methods and 'amg' in args.methods:
        p.error('AmgX requires one GPU per process. Remove --local or choose native methods.')
    if len(args.cpus) < (1 if args.local else count):
        p.error('Specify one CPU per process')
    try:
        args.devices = select_devices(args.ids, count, os.environ)
    except ValueError as exc:
        p.error(str(exc))
    if args.weights and (args.local or len(args.counts) != 1 or count < 2 or len(args.weights) != count):
        p.error('Weights require one value per MPI rank and a single multi-rank count.')
    if not args.methods or 'amg' in args.methods:
        for field, choices, default in (
                ('amgx_comm', ('MPI', 'MPI_DIRECT'), 'MPI_DIRECT' if args.transport == 'MPI_DIRECT' else 'MPI'),
                ('amgx_profile', ('DEFAULT', 'COMPACT'), 'DEFAULT'),
                ('amgx_selector', ('SIZE_2', 'SIZE_4', 'SIZE_8'), None)):
            key = 'SU2_CUDA_' + field.upper()
            if default is None:
                default = 'SIZE_8' if args.amgx_profile == 'COMPACT' else 'SIZE_2'
            value = getattr(args, field) or os.environ.get(key, default)
            if value not in choices:
                p.error(f'Invalid {key}={value}')
            setattr(args, field, value)
    return args


def combinations(args):
    for method in args.methods or METHODS:
        for n in args.counts:
            if not (args.local and n > 1 and method == 'amg'):
                yield method, n


def main():
    args = parse_args()
    failures = []
    for grid in args.grids:
        for family in args.families:
            for method, n in combinations(args):
                try:
                    run(args, family, grid, method, n)
                except (RuntimeError, ValueError) as e:
                    failures.append(str(e))
                    print(str(e), flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} failed')


if __name__ == '__main__':
    main()
