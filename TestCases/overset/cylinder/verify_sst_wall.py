#!/usr/bin/env python3
"""Check lagged SST wall spacing across MPI cuts and on skewed first layers."""

import argparse
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from verify import require

NX, NY = 120, 20
DX, DY = 0.001, 0.01


def mesh(path, shift, phase):
    # The endpoints of each symmetry gap also belong to viscous faces. An MPI
    # cut across the gap can leave the opposite wall face off the local rank.
    edges = {'farfield': [], 'cylinder': [], 'gap': []}
    for i in range(NX):
        gap = 1 < i < NX - 2 and i % 2 == phase
        edges['gap' if gap else 'cylinder'].append((i, i+1))
        p = NY*(NX+1) + i
        edges['farfield'].append((p+1, p))
    for j in range(NY):
        p = j*(NX+1)
        edges['farfield'].extend([(p+NX+1, p), (p+NX, p+2*NX+1)])
    with path.open('w') as f:
        print('NDIME= 2\nNELEM=', NX*NY, file=f)
        for j in range(NY):
            for i in range(NX):
                p = j*(NX+1) + i
                print(9, p, p+1, p+NX+2, p+NX+1, j*NX+i, file=f)
        print('NPOIN=', (NX+1)*(NY+1), file=f)
        for j in range(NY+1):
            for i in range(NX+1):
                print(i*DX + j*shift, j*DY, j*(NX+1)+i, file=f)
        print('NMARK=', len(edges), file=f)
        for tag, pairs in edges.items():
            print('MARKER_TAG=', tag, file=f)
            print('MARKER_ELEMS=', len(pairs), file=f)
            for a, b in pairs:
                print(3, a, b, file=f)


def run(args, root, ranks, shift, phase):
    work = root / f'np{ranks}-shift{shift}-phase{phase}'
    work.mkdir()
    mesh(work/'mesh.su2', shift, phase)
    # One interior row selects lagged mode without changing the wall values.
    (work/'input.dci').write_text(f'SU2_DCI_LAGGED 1\n{(NX+1)*(NY+1)} 0 1\n1800 1 1801 1.0\n')
    options = {
        'MARKER_OVERSET': 'MARKER_SYM= ( gap )',
        'OVERSET_DCI_OUTPUT': 'OVERSET_DCI_FILENAME= input.dci',
        'ITER': 'ITER= 1',
        'CFL_NUMBER': 'CFL_NUMBER= 0.0001',
        'OUTPUT_FILES': 'OUTPUT_FILES= ( RESTART )',
        'OUTPUT_WRT_FREQ': 'OUTPUT_WRT_FREQ= 1',
    }
    cfg = Path(__file__).with_name('sst.cfg').read_text().splitlines()
    (work/'case.cfg').write_text(''.join(options.get(line.split('=')[0].strip(), line)+'\n' for line in cfg))
    cmd = [args.mpiexec, '-n', str(ranks)] if ranks > 1 else []
    with (work/'solver.log').open('w') as log:
        subprocess.run(cmd + [str(args.binary), 'case.cfg'], cwd=work, env=dict(os.environ, OMP_NUM_THREADS='1'),
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    require('Overset snapshot update' in (work/'solver.log').read_text(), 'Lagged DCI was not active')
    with (work/'restart_sst.dat').open('rb') as f:
        magic, width, count, precision, _ = struct.unpack('=5i', f.read(20))
        require((magic, count, precision) == (535532, (NX+1)*(NY+1), 8), 'Unexpected restart format')
        names = [f.read(33).split(b'\0')[0].decode() for _ in range(width)]
        omega = names.index('Omega')
        row = struct.Struct(f'={width}d')
        return [row.unpack(f.read(row.size))[omega] for _ in range(NX+1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--np', type=int, default=4)
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--out', type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    require(args.np >= 1, 'Use a positive process count')
    root = Path(tempfile.mkdtemp(prefix='sst-spacing-', dir=args.out))
    print(root, flush=True)
    # At the first uniform step omega scales as 1 / |edge|^2. The skewed
    # case would fail if a perpendicular wall distance replaced the edge.
    ref = run(args, root, 1, 0.0, 0)
    require(math.isfinite(ref[0]) and ref[0] > 0, 'Invalid reference omega')
    for shift, phase in ((0.0, 0), (0.0, 1), (0.5*DY, 0)):
        expected = ref[0]*DY**2 / (DY**2 + shift**2)
        for ranks in sorted({1, args.np}):
            values = ref if (ranks, shift, phase) == (1, 0.0, 0) else run(args, root, ranks, shift, phase)
            bad = [(p, w) for p, w in enumerate(values) if not math.isclose(w, expected, rel_tol=1e-10)]
            require(not bad, f'{ranks} ranks, shift={shift}, phase={phase}, expected {expected}, mismatches {bad[:8]}')
            print(f'PASS ranks={ranks} shift={shift} phase={phase} wall points={len(values)} omega={expected:.12g}')


if __name__ == '__main__':
    main()
