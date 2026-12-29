#!/usr/bin/env python3
"""Generate two overlapping, disconnected 2-D grids in one SU2 mesh.

The Cartesian grid is complete, including all points inside the cylinder.
Only the physical boundaries and the outer O-grid perimeter are tagged.
The solver must identify holes and receptors and find donors on its own.
"""

import argparse
from math import cos, fsum, pi, sin
from pathlib import Path


N = 100
L = 5.0
CENTER = (0.021, -0.033)
R_WALL, R_OUT = 0.5, 2.0
N_THETA, N_RADIAL = 128, 48
FIRST_HEIGHT, MAX_HEIGHT = 0.0004, 0.075


def radii():
    """Find a capped geometric stretching with the prescribed first layer."""
    low, high = 1.0, 1.5
    for _ in range(60):
        ratio = (low + high) * 0.5
        dr = [min(FIRST_HEIGHT * ratio**j, MAX_HEIGHT) for j in range(N_RADIAL)]
        if fsum(dr) < R_OUT - R_WALL:
            low = ratio
        else:
            high = ratio
    return [R_WALL + fsum(dr[:j]) for j in range(N_RADIAL)] + [R_OUT]


def generate():
    def background(i, j):
        return j * (N + 1) + i

    points = [(2 * L * i / N - L, 2 * L * j / N - L) for j in range(N + 1) for i in range(N + 1)]
    elements = [
        (background(i, j), background(i+1, j), background(i+1, j+1), background(i, j+1))
        for j in range(N) for i in range(N)
    ]
    farfield = [(background(i, 0), background(i+1, 0)) for i in range(N)]
    farfield += [(background(N, j), background(N, j+1)) for j in range(N)]
    farfield += [(background(i+1, N), background(i, N)) for i in reversed(range(N))]
    farfield += [(background(0, j+1), background(0, j)) for j in reversed(range(N))]
    start = len(points)

    def ring(i, j):
        return start + j * N_THETA + i % N_THETA

    theta = [2 * pi * i / N_THETA for i in range(N_THETA)]
    points.extend((CENTER[0] + r*cos(t), CENTER[1] + r*sin(t)) for r in radii() for t in theta)
    elements.extend(
        (ring(i, j), ring(i, j+1), ring(i+1, j+1), ring(i+1, j))
        for j in range(N_RADIAL) for i in range(N_THETA)
    )
    markers = {
        "farfield": farfield,
        "cylinder": [(ring(i+1, 0), ring(i, 0)) for i in reversed(range(N_THETA))],
        "overset": [(ring(i, N_RADIAL), ring(i+1, N_RADIAL)) for i in range(N_THETA)],
    }
    return points, elements, markers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("mesh.su2"))
    args = parser.parse_args()
    points, cells, markers = generate()
    with args.out.open("w", encoding="ascii") as mesh:
        print("NDIME= 2", file=mesh)
        print("NELEM=", len(cells), file=mesh)
        for i, cell in enumerate(cells):
            print(9, *cell, i, file=mesh)
        print("NPOIN=", len(points), file=mesh)
        for i, (x, y) in enumerate(points):
            print(f"{x:.17g} {y:.17g} {i}", file=mesh)
        print("NMARK=", len(markers), file=mesh)
        for tag, edges in markers.items():
            print("MARKER_TAG=", tag, file=mesh)
            print("MARKER_ELEMS=", len(edges), file=mesh)
            for a, b in edges:
                print(3, a, b, file=mesh)
    print(f"{args.out}: {len(points)} points, {len(cells)} quads, {len(markers)} markers")


if __name__ == "__main__":
    main()
