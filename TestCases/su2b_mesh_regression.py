#!/usr/bin/env python3
"""Compare native SU2B reads with an ASCII mesh in the same executable.

Run with SU2_CFD, optionally --ranks 2 (CPU MPI) or --cuda (one visible GPU).
"""
import argparse
from itertools import accumulate
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def mesh(dim):
    # Split one row into triangles in 2D. A 3D column uses ordered linear hexes.
    points = [(i / 4, j / 3, k / 2)[:dim]
              for k in range(3 if dim == 3 else 1) for j in range(4) for i in range(5)]
    cells, wall, far = [], [], []
    for j in range(3):
        for i in range(4):
            p = j * 5 + i
            quad = (p, p + 1, p + 6, p + 5)
            if dim == 2:
                if j == 0:
                    cells += [(5, p, p + 1, p + 6), (5, p, p + 6, p + 5)]
                    wall.append((3, p, p + 1))
                else:
                    cells.append((9, *quad))
                if j == 2:
                    far.append((3, p + 6, p + 5))
                if i == 0:
                    far.append((3, p + 5, p))
                if i == 3:
                    far.append((3, p + 1, p + 6))
                continue
            wall.append((9, *reversed(quad)))
            far.append((9, *(v + 40 for v in quad)))
            for k in (0, 20):
                cells.append((12, *(v + k for v in quad), *(v + k + 20 for v in quad)))
                for edge, outer in enumerate((j == 0, i == 3, j == 2, i == 0)):
                    if outer:
                        a, b = quad[edge] + k, quad[(edge + 1) % 4] + k
                        far.append((9, a, b, b + 20, a + 20))
    return points, [(*row, i) for i, row in enumerate(cells)], {'wall': wall, 'far': far}


def write_mesh(path, dim, width, endian, reverse):
    points, cells, markers = mesh(dim)
    if not width:
        with path.open('w') as f:
            print('NDIME=', dim, file=f)
            print('NELEM=', len(cells), file=f)
            for row in cells:
                print(*row, file=f)
            print('NPOIN=', len(points), file=f)
            for i, xyz in enumerate(points):
                print(*xyz, i, file=f)
            print('NMARK=', len(markers), file=f)
            for tag, faces in markers.items():
                print('MARKER_TAG=', tag, file=f)
                print('MARKER_ELEMS=', len(faces), file=f)
                for row in faces:
                    print(*row, file=f)
        return
    word = 'I' if width == 4 else 'Q'
    with path.open('wb') as f:
        def put(fmt, *args):
            f.write(struct.pack(endian + fmt, *args))

        def connectivity(rows):
            put(word, len(rows))
            put(word * (len(rows) + 1), 0, *accumulate(map(len, rows)))
            for row in rows:
                put(word * len(row), *row)

        put('4i', width, 1, 1, dim)
        connectivity(cells[::-1] if reverse else cells)
        put(word, len(points))
        for i, xyz in enumerate(points):
            put('d' * dim + word, *xyz, i)
        put('i', len(markers))
        for tag, faces in markers.items():
            put('65s', tag.encode())
            connectivity(faces)


def solve(args, dim, width=0, endian='<', reverse=False):
    fmt = 'SU2B' if width else 'SU2'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        name = 'grid.' + fmt.lower()
        write_mesh(root / name, dim, width, endian, reverse)
        cfg = f"""SOLVER= EULER
MESH_FILENAME= {name}
MESH_FORMAT= {fmt}
MACH_NUMBER= 0.5
AOA= 4.0
MARKER_EULER= (wall)
MARKER_MONITORING= (wall)
MARKER_FAR= (far)
ITER= 2
MGLEVEL= 0
CFL_NUMBER= 1
MUSCL_FLOW= NO
CONV_NUM_METHOD_FLOW= ROE
TIME_DISCRE_FLOW= EULER_EXPLICIT
OUTPUT_FILES= (RESTART)
RESTART_FILENAME= state
VOLUME_OUTPUT= (COORDINATES, SOLUTION)
"""
        if args.cuda:
            cfg += 'ENABLE_CUDA= YES\nCUDA_FLOW= YES\n'
        (root / 'run.cfg').write_text(cfg)
        cmd = [str(args.solver.resolve()), 'run.cfg']
        if args.ranks > 1:
            cmd = [args.mpiexec, '-n', str(args.ranks)] + cmd
        result = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=90, env=dict(os.environ, SU2_CUDA_FAST_MESH='1'))
        if result.returncode or 'Exit Success' not in result.stdout:
            raise RuntimeError(result.stdout[-2400:])
        expected_pool = bool(args.cuda and width and dim == 3 and not reverse)
        if ('SU2B: pooled' in result.stdout) != expected_pool:
            raise RuntimeError('Unexpected hexahedron allocation path')
        return (root / 'state.dat').read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solver', type=Path)
    parser.add_argument('--ranks', type=int, default=1)
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    if args.cuda and (args.ranks != 1 or not os.getenv('CUDA_VISIBLE_DEVICES')
                      or ',' in os.environ['CUDA_VISIBLE_DEVICES']):
        parser.error('Select exactly one visible device and one rank for --cuda')
    for dim in (2, 3):
        ref = solve(args, dim)
        for width, endian, reverse in [(4, '<', False), (8, '<', False), (4, '>', False),
                                       (8, '>', False), (8, '<', True)]:
            if solve(args, dim, width, endian, reverse) != ref:
                raise AssertionError((dim, width, endian, reverse))
            print('PASS', dim, width, endian, 'reversed' if reverse else 'ordered')


if __name__ == '__main__':
    main()
