#!/usr/bin/env python3
"""Verify native PLT output and integrated forces using a split background and one O-grid."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

from generate_mesh import N, generate

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_plt(path):
    """Read this test's small TDV112 files independently using the standard library."""
    with path.open('rb') as file:
        def values(n, dtype='i'):
            fmt = f'<{n}{dtype}'
            return struct.unpack(fmt, file.read(struct.calcsize(fmt)))

        def get(dtype='i'):
            return values(1, dtype)[0]

        def text():
            return ''.join(map(chr, iter(get, 0)))

        require(file.read(8) == b'#!TDV112' and values(2) == (1, 0), path)
        text()
        fields = [text() for _ in range(get())]
        zones = []
        while (flag := get('f')) == 299:
            name = text()
            values(2)
            get('d')
            _, kind, locations = values(3)
            require(locations == 1, 'missing variable locations')
            loc = values(len(fields))
            require(values(2) == (0, 0), 'unexpected face neighbor map')
            n, m = values(2)
            require(values(4) == (0,)*4 and n > 0 and m > 0, name)
            zones.append((name, {1: 2, 3: 4}[kind], n, m, loc))
        require(flag == 357, 'header')
        out = []
        for name, width, n, m, loc in zones:
            require(get('f') == 299 and values(len(fields)) == (2,)*len(fields), name)
            require(values(3) == (0, 0, -1), name)
            bounds = [values(2, 'd') for _ in fields]
            data = {}
            for key, cell, limits in zip(fields, loc, bounds):
                a = values(m if cell else n, 'd')
                require(limits == (min(a), max(a)) and all(map(math.isfinite, a)), (name, key))
                data[key] = a
            conn = [values(width) for _ in range(m)]
            require(all(0 <= p < n for row in conn for p in row), name)
            out.append((name, data, conn))
        require(not file.read(1), 'trailing PLT bytes')
        return out


def exercise(args, base, name, model='rans', mix=True, plot=True, bad=None):
    root = base/name
    root.mkdir()
    subprocess.run([sys.executable, str(HERE/'generate_mesh.py')], cwd=root, check=True, stdout=subprocess.DEVNULL)
    points, cells, markers = generate()
    cfg = (HERE/(model+'.cfg')).read_text()
    cfg = re.sub(r'^ITER=.*$', 'ITER= 4', cfg, flags=re.M)
    cfg = re.sub(r'^OUTPUT_FILES=.*$', 'OUTPUT_FILES= (RESTART)', cfg, flags=re.M)
    if plot:
        cfg += '\nOVERSET_TECPLOT= YES\nOVERSET_TECPLOT_DIR= final\n'
    if mix:
        cfg += '\nOVERSET_MIXSUR_FILENAME= wall.mixsur\n'
        # The two Cartesian halves share a full row. The ring only overlaps.
        # Include one deliberately masked copy of a boundary segment.
        segs = [(b, a) for a, b in markers['cylinder']]
        with (root/'wall.mixsur').open('w') as f:
            print('SU2_MIXSUR 1', len(points), len(cells), 3, 3, 1, file=f)
            north = 1 if bad == 'empty' else 2
            ring = 1 if bad == 'disconnected' else 3
            print('south north ring', N*N//2, 1, N*N, north, len(cells), ring, file=f)
            print('cylinder skin 2', len(segs)+1, file=f)
            print(3 if bad == 'duplicate' else 1, *segs[0], file=f)
            for k, edge in enumerate(segs):
                print(0 if bad == 'gap' and k == 2 else 3, *edge, file=f)
    (root/'case.cfg').write_text(cfg)
    cmd = [str(args.binary), 'case.cfg']
    if args.np > 1:
        cmd = [args.mpiexec, '-n', str(args.np)] + cmd
    with (root/'solver.log').open('w') as log:
        result = subprocess.run(cmd, cwd=root, env=dict(os.environ, OMP_NUM_THREADS='1'),
                                stdout=log, stderr=subprocess.STDOUT, timeout=120)
    log = (root/'solver.log').read_text()
    if bad:
        expected = {'duplicate': 'duplicate active panel', 'gap': 'open wall line',
                    'disconnected': 'disconnected block south', 'empty': 'empty source block north'}[bad]
        require(result.returncode and expected in log and not (root/'final').exists(), log[-1000:])
        require('Begin Solver' not in log and not (root/'restart_rans.dat').exists(), 'Late geometry rejection')
        return 'rejected'
    require(not result.returncode and 'Exit Success' in log, log[-1500:])
    if not plot:
        require(not (root/'final').exists(), 'unexpected PLT files')
        return 'no output'
    require(sorted(p.name for p in (root/'final').iterdir()) == ['volume.plt', 'wall.plt'], 'PLT file list')
    zones = read_plt(root/'final/volume.plt')
    require(len(zones) == 2, 'cluster count')
    if mix:
        require([z[0] for z in zones] == ['C01 south+north', 'C02 ring'], 'cluster identity')
        require(set(zones[0][1]['BlockID']) == {1, 2} and set(zones[1][1]['BlockID']) == {3}, 'block IDs')
    all_ids = []
    for _, data, conn in zones:
        if model == 'sst':
            require(any(k.startswith('TKE') for k in data) and any(k.startswith('Omega') for k in data), 'SST fields')
        for i, row in enumerate(conn):
            cid = int(data['CellID'][i])
            all_ids.append(cid)
            require(tuple(data['PointID'][p] for p in row) == cells[cid], 'cell connectivity')
            require(data['HasHole'][i] == any(data['OversetStatus'][p] == 0 for p in row), 'hole mask')
    require(sorted(all_ids) == list(range(len(cells))), 'cell coverage')
    [(part, d, conn)] = read_plt(root/'final/wall.plt')
    require(part == 'cylinder' and len(conn) == len(markers['cylinder']), 'wall topology')
    if not mix:
        return 'native wall'
    # Exact linear segment force and moment, independent of the C++ Gauss rule.
    cd = cl = cm = 0.
    shear = [d.get(k, [0.]*len(d['Cp'])) for k in ('Cf_x','Cf_y')]
    for i, j in conn:
        x, y = d['X_m'][i]-.021, d['Y_m'][i]+.033
        dx, dy = d['X_m'][j]-d['X_m'][i], d['Y_m'][j]-d['Y_m'][i]
        length = math.hypot(dx, dy)
        for p, t in ((i, 1/3), (j, 2/3)):
            fx = (shear[0][p]*length - d['Cp'][p]*dy)/2
            fy = (shear[1][p]*length + d['Cp'][p]*dx)/2
            cd += fx
            cl += fy
            cm += (x+t*dx)*fy - (y+t*dy)*fx
    with next(root.glob('history*.csv')).open() as f:
        last = {k.strip(): float(v) for k, v in list(csv.DictReader(f, skipinitialspace=True))[-1].items()}
    error = max(abs(last[k]-v) for k, v in [('CL',cl), ('CD',cd), ('CMz',cm)])
    require(error < 1e-8 and 'masked=1 ' in log, (name, error))
    return dict(CL=cl, CD=cd, CMz=cm, history_error=error, volume_zones=2, wall_zones=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('--mpiexec', default='mpiexec')
    p.add_argument('--np', type=int, default=1)
    p.add_argument('--out', type=Path, default=Path.cwd())
    args = p.parse_args()
    args.binary = args.binary.resolve(strict=True)
    base = Path(tempfile.mkdtemp(prefix='native-plt-', dir=args.out))
    print(base, flush=True)
    results = {m: exercise(args, base, m, m) for m in ('euler', 'rans', 'sst')}
    results['plain'] = exercise(args, base, 'plain', mix=False)
    results['loads'] = exercise(args, base, 'loads', plot=False)
    results['off'] = exercise(args, base, 'off', mix=False, plot=False)
    for name in ('duplicate', 'gap', 'disconnected', 'empty'):
        results[name] = exercise(args, base, name, bad=name)
    for a, b in [('rans','loads'), ('plain','off')]:
        for filename in ['restart_rans.dat', 'history_rans.csv']:
            require((base/a/filename).read_bytes() == (base/b/filename).read_bytes(), (a,b,filename))
    require((base/'rans/restart_rans.dat').read_bytes() == (base/'plain/restart_rans.dat').read_bytes(),
            'wall integration changed the fixed-incidence flow field')
    (base/'checks.json').write_text(json.dumps(results, indent=2)+'\n')
    print('PASS', results)


if __name__ == '__main__':
    main()
