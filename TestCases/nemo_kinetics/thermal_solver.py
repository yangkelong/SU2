#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare AIR-5 baths and an inviscid constant-area post-shock duct."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_nemo_regression import fields, check
from nemo_kinetics.thermal_reference import Model


def grid(nx, ny, length, width):
    stride = nx + 1
    lines = ['NDIME= 2', f'NELEM= {nx*ny}']
    for j in range(ny):
        for i in range(nx):
            k = j*stride + i
            lines.append(f'9 {k} {k+1} {k+1+stride} {k+stride} {j*nx+i}')
    lines.append(f'NPOIN= {stride*(ny+1)}')
    for k in range(stride*(ny+1)):
        lines.append(f'{length*(k%stride)/nx:.17g} {width*(k//stride)/ny:.17g} {k}')
    lines.append('NMARK= 4')
    for tag, a, step, count in [('bottom', 0, 1, nx), ('exit', nx, stride, ny),
                               ('top', ny*stride+nx, -1, nx), ('inlet', ny*stride, -stride, ny)]:
        lines.extend([f'MARKER_TAG= {tag}', f'MARKER_ELEMS= {count}'])
        for k in range(a, a+step*count, step):
            lines.append(f'3 {k} {k+step}')
    return '\n'.join(lines)+'\n'


def run(args, state, dest, device):
    dest.mkdir(parents=True)
    duct = args.case == 'duct'
    n = args.resolution
    frozen = args.case == 'frozen'
    ux = state['u'] if duct else 0.
    cfg = dict(SOLVER='NEMO_EULER', FLUID_MODEL='SU2_NONEQ', GAS_MODEL='AIR-5',
               GAS_COMPOSITION='(.77,.23,0,0,0)', FROZEN_MIXTURE='YES' if frozen else 'NO',
               MACH_NUMBER=ux/state['a'], FREESTREAM_PRESSURE=state['p'], FREESTREAM_TEMPERATURE=state['t'],
               FREESTREAM_TEMPERATURE_VE=state['tv'], INIT_OPTION='TD_CONDITIONS', VT_RESIDUAL_LIMITING='NO',
               NUM_METHOD_GRAD='GREEN_GAUSS', CONV_NUM_METHOD_FLOW='AUSM', MUSCL_FLOW='NO',
               TIME_DISCRE_FLOW='EULER_EXPLICIT', CFL_NUMBER=.55, CONV_STARTITER=1000000,
               MESH_FILENAME='mesh.su2', OUTPUT_PRECISION=16, OUTPUT_FILES='(PARAVIEW)',
               VOLUME_OUTPUT_PRECISION='DOUBLE', VOLUME_OUTPUT='(COORDINATES,SOLUTION,PRIMITIVE)',
               VOLUME_FILENAME='field', CONV_FILENAME='history', TABULAR_FORMAT='CSV',
               HISTORY_OUTPUT='(ITER,RMS_RES,FLOW_ITER_TIME)', HISTORY_WRT_FREQ_INNER=1)
    if args.implicit:
        cfg.update(TIME_DISCRE_FLOW='EULER_IMPLICIT', LINEAR_SOLVER='FGMRES', LINEAR_SOLVER_PREC='LU_SGS',
                   LINEAR_SOLVER_ITER=25, LINEAR_SOLVER_ERROR=1.e-11)
    if args.mode != 'native':
        cfg.update(NEMO_KINETICS='TABLE_2T', NEMO_MECHANISM_FILE=args.mechanism.resolve(strict=True))
    if args.mode == 'thermal':
        cfg.update(NEMO_THERMO_FILE=args.thermo.resolve(strict=True))
    if duct:
        mesh = grid(n, 2, .02, .004)
        cfg.update(MARKER_SYM='(bottom,top)', MARKER_SUPERSONIC_OUTLET='(exit)',
                   MARKER_SUPERSONIC_INLET=f"(inlet,{state['t']},{state['p']},{ux},0,0)",
                   INLET_GAS_COMPOSITION='(.77,.23,0,0,0)', INLET_TEMPERATURE_VE=state['tv'],
                   ITER=20*n, OUTPUT_WRT_FREQ=20*n)
    else:
        mesh = grid(5, 5, 1., 1.)
        cfg.update(MARKER_SYM='(bottom,exit,top,inlet)', TIME_DOMAIN='YES', TIME_MARCHING='TIME_STEPPING',
                   TIME_STEP=2.e-6/n, TIME_ITER=n, UNST_CFL_NUMBER=0, MAX_TIME=3.e-6,
                   OUTPUT_WRT_FREQ=max(1, n//20), HISTORY_WRT_FREQ_TIME=1)
    if device:
        cfg.update(ENABLE_CUDA='YES', CUDA_FLOW='YES')
    (dest/'mesh.su2').write_text(mesh)
    (dest/'run.cfg').write_text(''.join(f'{key}= {value}\n' for key, value in cfg.items()))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS='1', SU2_CUDA_GPUS='1')
    if args.implicit and device:
        env.update(SU2_CUDA_LU_SGS='LEVEL', SU2_NEMO_LINEAR_REPORT='1')
    cmd = [args.binary.resolve(), '-t', '1', 'run.cfg']
    if args.mpiexec:
        cmd = [args.mpiexec.resolve(), '-n', str(len(args.buses))] + cmd
        if device:
            env['SU2_CUDA_COMM'] = 'MPI_DIRECT'
    log = dest/'solver.log'
    with log.open('w') as f:
        result = subprocess.run(cmd, cwd=dest, env=env, stdout=f,
                                stderr=subprocess.STDOUT, timeout=600)
    text = log.read_text(errors='replace')
    check(result.returncode == 0 and 'Exit Success' in text, f'Solver failed, see {log}')
    if device:
        found = re.findall(r'\[cuda_nemo\] pci=(\S+) air-5', text.lower())
        scheme = 'implicit' if args.implicit else 'explicit'
        check(set(found) == set(args.buses) and f'FP64 AUSM {scheme} ' in text, f'Invalid backend in {log}')
        if args.implicit:
            check('[CUDA_NEMO_LINEAR]' in text and 'reduction=DETERMINISTIC' in text and
                  'FGMRES LU_SGS LEVEL' in text, 'Missing implicit solve')
        if args.mpiexec:
            check(text.count('[CUDA_NEMO_MPI] transport=MPI_DIRECT') >= len(args.buses), 'Wrong communication')
    else:
        check('[CUDA_NEMO]' not in text, f'Expected CPU in {log}')
    if args.mode != 'native':
        expected = 'TABLE_2T' if args.mode == 'thermal' else 'SU2_NATIVE'
        marker = '[CUDA_NEMO]' if device else '[NEMO]'
        check(text.count(f'{marker} kinetics=TABLE_2T thermo={expected}') >= (len(args.buses) if device else 1),
              f'Wrong model in {log}')
    else:
        check('kinetics=TABLE_2T' not in text, f'Expected native in {log}')


COLUMNS = ['T', 'Tv', 'p', 'rho', 'u', 'rhoE', 'rhoEve', 'N2', 'O2', 'NO', 'N', 'O']


def values(a):
    rho = np.column_stack([a[f'Density_{i}'] for i in range(5)])
    density = rho.sum(1)
    check(np.min(rho) >= 0. and np.min(density) > 0., 'Invalid composition')
    return np.column_stack([a['Temperature_tr'], a['Temperature_ve'], a['Pressure'], density,
                            a['Momentum'][:, 0]/density, a['Energy'], a['Energy_ve'], rho/density[:, None]])


def reference_values(s):
    u = s.get('u', 0.)
    return np.array([s['t'], s['tv'], s['p'], s['density'], u,
                     s['rhoE']+.5*s['density']*u*u, s['rhoEve'], *s['y']])


def invariants(a, masses, duct):
    y = a[:, 7:]/masses
    mass = a[:, 3]
    q = np.column_stack([mass, mass*(y @ [2, 0, 1, 1, 0]), mass*(y @ [0, 2, 1, 0, 1]), a[:, 5]])
    if duct:
        u = a[:, 4]
        q[:, 3] += a[:, 2]
        q = np.column_stack([q*u[:, None], mass*u*u+a[:, 2]])
    return q


def report(args, model, state):
    duct = args.case == 'duct'
    n = args.resolution
    base = args.out
    files = sorted(x.name for x in (base/'cpu').glob('field*.vtu'))
    check(files == ['field.vtu'] if duct else len(files) > 1 and files[-1] == f'field_{n-1:05d}.vtu',
          'Missing final step')
    lanes = ['cpu', 'gpu'] if args.pci else ['cpu']
    result = dict(case=args.case, mode=args.mode, resolution=n, pci=args.pci, implicit=args.implicit)
    history = {}
    for lane in lanes:
        data = np.loadtxt(base/lane/'history.csv', delimiter=',', skiprows=1)
        check(len(data) == (20*n if duct else n) and np.all(np.isfinite(data)), 'Bad history length or value')
        history[lane] = dict(steps=len(data), iteration_seconds=float(sum(data[:, 3])),
                             initial_log_rms_eve=float(data[0, -1]), final_log_rms_eve=float(data[-1, -1]))
    result['history'] = history
    if args.implicit and args.pci:
        gpu_log = (base/'gpu'/'solver.log').read_text(errors='replace')
        rows = re.findall(r'\[CUDA_NEMO_LINEAR\] it=(\d+) estimate=\S+ true=(\S+) relaxed=(\d+) clipped=(\d+)', gpu_log)
        check(len(rows) >= history['gpu']['steps'], 'Missing solver diagnostics')
        samples = np.array(rows, dtype=float)
        check(np.isfinite(samples).all(), 'Non-finite solver diagnostics')
        result['linear'] = dict(steps_max=int(samples[:, 0].max()), true_max=float(samples[:, 1].max()),
                                relaxed=int(samples[:, 2].sum()), clipped=int(samples[:, 3].sum()))
        check(result['linear']['true_max'] < 1.e-8 and not samples[:, 2:].any(), 'Inexact or clipped update')
    snapshots = {lane: [] for lane in lanes}
    scales = np.zeros(len(COLUMNS))
    delta = np.zeros(len(COLUMNS))
    sample = []
    raw_max = {}
    spread = 0.
    for file in files:
        a = {lane: fields(base/lane/file) for lane in lanes}
        b = {lane: values(v) for lane, v in a.items()}
        if args.pci:
            check(np.array_equal(a['cpu'][''], a['gpu']['']), 'Mesh mismatch')
            for key in ['Energy', 'Energy_ve', 'Momentum', 'Velocity', 'Mach']+[f'Density_{i}' for i in range(5)]:
                raw_max[key] = max(raw_max.get(key, 0.), float(np.max(np.abs(a['cpu'][key]-a['gpu'][key]))))
            delta = np.maximum(delta, np.max(np.abs(b['cpu']-b['gpu']), axis=0))
        scales = np.maximum(scales, np.max(np.abs(b['cpu']), axis=0))
        if duct:
            x, idx = np.unique(a['cpu'][''][:, 0], return_inverse=True)
            idx = idx.reshape(-1)
            check(len(x) == n+1 and np.all(np.bincount(idx) == 3), 'Missing duct nodes')
            sample.extend(x)
        else:
            # SU2 writes the updated solution after step i under zero-based file index i.
            sample.append((int(Path(file).stem.split('_')[-1])+1)*2.e-6/n)
            idx = np.zeros(len(b['cpu']), dtype=int)
        for lane, v in b.items():
            mean = np.column_stack([np.bincount(idx, weights=col)/np.bincount(idx) for col in v.T])
            spread = max(spread, float(np.max(np.abs(v-mean[idx])/np.maximum(1., np.abs(mean[idx])))))
            snapshots[lane].extend(mean)
    result.update(samples=len(sample), transverse_or_bath_spread=spread, raw_max_abs=raw_max)
    if args.pci:
        # Nondimensionalize T, Tv, p, rho, u, energy densities by their field maxima.
        # Use absolute errors for mass fractions and a unit floor for quiescent velocity.
        result['max_abs'] = dict(zip(COLUMNS, delta))
        scaled = delta/np.r_[np.maximum(scales[:7], [1., 1., 1., 1.e-30, 1., 1., 1.]), np.ones(5)]
        result['cpu_gpu'] = dict(zip(COLUMNS, scaled))
        check(max(scaled) < 1.e-8 and raw_max['Momentum'] < 1.e-7, 'CPU and GPU disagree')
    matrices = {key: np.array(rows) for key, rows in snapshots.items()}
    if args.mode == 'thermal':
        if duct:
            ref = model.relax(state, sample)
            start = state
        else:
            start = model.state(state['rho'], state['t'], state['tv'], args.case == 'frozen')
            ref = model.bath(start['rho'], start['t'], start['tv'], sample, args.case == 'frozen')
        target = np.array([reference_values(s) for s in ref])
        initial = invariants(reference_values(start)[None, :], model.mass, duct)[0]
        labels = ['mass', 'N', 'O', 'energy'] + (['momentum'] if duct else [])
        for key, v in matrices.items():
            q = invariants(v, model.mass, duct)
            drift = np.max(np.abs(q/initial - 1.), axis=0)
            result[key] = dict(drift=dict(zip(labels, drift)),
                               mean_abs=dict(zip(COLUMNS, np.mean(np.abs(v-target), axis=0))),
                               max_abs=dict(zip(COLUMNS, np.max(np.abs(v-target), axis=0))),
                               end=dict(zip(COLUMNS, v[-1])))
        matrices['reference'] = target
        result['reference_end'] = dict(zip(COLUMNS, target[-1]))
    header = ['x_m' if duct else 'time_s'] + [f'{name}_{col}' for name in matrices for col in COLUMNS]
    np.savetxt(base/'profiles.csv', np.column_stack([sample, *matrices.values()]), header=','.join(header),
               delimiter=',', comments='', fmt='%.17g')
    (base/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if args.mode == 'thermal':
        check(spread < 1.e-8, f'Unexpected spatial variation {spread}')
        for key in lanes:
            r = result[key]
            check(max(r['drift'].values()) < (1.e-8 if duct else 1.e-11), f'Conservation: {r["drift"]}')
            check(max(r['max_abs'][k]/max(abs(result['reference_end'][k]), 1.) for k in ('T', 'Tv', 'p'))
                  < (4. if duct else 1.)/n, 'Discretization error too large')
            if args.case == 'frozen':
                check(max(r['max_abs'][k] for k in COLUMNS[7:]) < 1.e-13, 'Composition changed in frozen bath')
    print('PASS', args.case, n, args.mode, result.get('cpu_gpu', {}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'mechanism', 'thermo', 'raw', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--case', choices=('bath', 'frozen', 'duct'), required=True)
    p.add_argument('--resolution', type=int, required=True, help='Physical steps per 2 us or cells per 20 mm')
    p.add_argument('--mode', choices=('thermal', 'kinetics', 'native'), default='thermal')
    p.add_argument('--pci', help='Comma-separated PCI addresses in CUDA_VISIBLE_DEVICES order. Omit for CPU only.')
    p.add_argument('--mpiexec', type=Path, help='MPI launcher for one rank per visible GPU')
    p.add_argument('--implicit', action='store_true', help='Use implicit Euler, FGMRES and LU-SGS')
    args = p.parse_args()
    check(args.resolution >= 20, 'Use at least 20 steps or intervals')
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    args.buses = [s.lower()[-12:] for s in args.pci.split(',')] if args.pci else []
    if args.pci:
        ids = device.split(',')
        check(len(set(ids)) == len(ids) == len(args.buses) == len(set(args.buses)) and
              all(re.fullmatch(r'GPU-[0-9a-fA-F-]{36}', s) for s in ids), 'Expose one UUID per PCI address')
    check(bool(args.mpiexec) == (len(args.buses) > 1), 'MPI tests require a launcher and multiple devices')
    model = Model(args.raw, args.mechanism)
    _, state = model.shock(t=1200.)
    # The tangential velocity survives the frozen front. Align x with the post-shock flow.
    state.update(u=math.hypot(state['u'], 4000.))
    run(args, state, args.out/'cpu', '')
    if args.pci:
        run(args, state, args.out/'gpu', device)
    report(args, model, state)


if __name__ == '__main__':
    main()
