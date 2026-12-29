#!/usr/bin/env python3
"""Check the actual SU2 mesh and optional solver-generated overset assembly.

Uses only Python's standard library. Neither the mesh generator nor the
solver's search/interpolation implementation is imported here.
"""

import argparse
from collections import Counter, defaultdict
import json
from math import fsum, hypot, isfinite
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_mesh(path):
    lines = iter(path.read_text().splitlines())

    def header(name):
        key, sep, val = next(lines).partition("=")
        require(sep and key.strip() == name, f"Expected {name}")
        return val.strip()

    require(header("NDIME") == "2", "Expected a planar mesh")
    quads, points, markers = [], [], {}
    for i in range(int(header("NELEM"))):
        kind, a, b, c, d, uid = map(int, next(lines).split())
        require(kind == 9 and uid == i, "Invalid quadrilateral or ID")
        quads.append((a, b, c, d))
    for i in range(int(header("NPOIN"))):
        x, y, uid = next(lines).split()
        require(int(uid) == i and isfinite(float(x)) and isfinite(float(y)), "Invalid point or ID")
        points.append((float(x), float(y)))
    for _ in range(int(header("NMARK"))):
        tag = header("MARKER_TAG")
        require(tag not in markers, f"Repeated boundary {tag}")
        markers[tag] = []
        for _ in range(int(header("MARKER_ELEMS"))):
            kind, a, b = map(int, next(lines).split())
            require(kind == 3, "Expected a boundary segment")
            markers[tag].append((a, b))
    require(not any(s.strip() for s in lines), "Trailing mesh data")
    return points, quads, markers


def component(start, adjacency, allowed):
    visited, todo = {start}, [start]
    while todo:
        nbr = (adjacency[todo.pop()] & allowed) - visited
        visited.update(nbr)
        todo.extend(nbr)
    return visited


def orientation(a, b, c):
    return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])


def audit_mesh(points, quads, markers):
    require(set(markers) == {"farfield", "cylinder", "overset"}, "Incorrect marker set")
    all_ids = set(range(len(points)))
    adjacency, incidence = defaultdict(set), defaultdict(set)
    oriented = set()
    for cell, quad in enumerate(quads):
        require(len(set(quad)) == 4 and set(quad) <= all_ids, f"Bad vertices of cell {cell}")
        for a, b, c in zip(quad, quad[1:]+quad[:1], quad[2:]+quad[:2]):
            require(orientation(points[a], points[b], points[c]) > 0, f"Non-convex quad {cell}")
            require((a, b) not in oriented, f"Repeated directed edge {a}, {b}")
            oriented.add((a, b))
            adjacency[a].add(b)
            adjacency[b].add(a)
            incidence[a].add(cell)
    exposed = {(a, b) for a, b in oriented if (b, a) not in oriented}
    boundary = [edge for edges in markers.values() for edge in edges]
    require(len(boundary) == len(exposed) and set(boundary) == exposed, "Boundary mismatch")
    tags = {name: {a for a, _ in edges} for name, edges in markers.items()}
    for name, edges in markers.items():
        require(len(tags[name]) == len(edges) and tags[name] == {b for _, b in edges},
                f"Not a closed perimeter: {name}")
    bg = component(next(iter(tags["farfield"])), adjacency, all_ids)
    fg = component(next(iter(tags["cylinder"])), adjacency, all_ids)
    require(bg.isdisjoint(fg) and bg | fg == all_ids, "Expected two disconnected grids")
    require(tags["overset"] | tags["cylinder"] <= fg and tags["farfield"] <= bg,
            "Markers on wrong grid")
    cx, cy = (fsum(points[i][k] for i in tags["cylinder"])/len(tags["cylinder"]) for k in (0, 1))
    radius = [hypot(x-cx, y-cy) for x, y in points]
    for tag, target in (("cylinder", 0.5), ("overset", 2.0)):
        require(max(abs(radius[i]-target) for i in tags[tag]) < 1e-12, f"Unexpected {tag} radius")
    require(len(bg) == 101**2 and len(fg) == 49*128, "Wrong grid resolution")
    for i in bg:
        x, y = points[i]
        require(abs(x*10-round(x*10)) < 1e-12 and abs(y*10-round(y*10)) < 1e-12 and
                max(abs(x), abs(y)) <= 5.0, "Unexpected Cartesian coordinate")
    require(len({points[i] for i in bg}) == len(bg), "Duplicate Cartesian point")
    stats = dict(points=len(points), quads=len(quads), background=len(bg), foreground=len(fg),
                 boundary_edges={tag: len(edges) for tag, edges in markers.items()},
                 center=[cx, cy], background_points_inside_solid=sum(radius[i] < .5 for i in bg))
    return stats, (adjacency, incidence, bg, fg, tags, radius)


def read_assembly(path, n):
    data = iter(path.read_text().split())
    require((next(data), next(data)) == ("SU2_DCI", "1"), "Invalid assembly header")
    count, nh, nr = [int(next(data)) for _ in range(3)]
    require(count == n and 0 < nh < count and 0 < nr < count-nh, "Invalid point counts")
    holes = {int(next(data)) for _ in range(nh)}
    require(len(holes) == nh, "Duplicate hole")
    rows = {}
    for _ in range(nr):
        r, nd = int(next(data)), int(next(data))
        require(0 <= r < n and r not in rows and r not in holes and 1 <= nd <= 4,
                f"Invalid receiver {r} or stencil length {nd}")
        rows[r] = {int(next(data)): float(next(data)) for _ in range(nd)}
        require(len(rows[r]) == nd, f"Duplicate donor at point {r}")
    require(next(data, None) is None, "Trailing assembly data")
    return holes, rows


def audit_assembly(points, quads, topology, holes, rows):
    adjacency, incidence, bg, fg, tags, radius = topology
    receiver = set(rows)
    solve = (bg | fg) - receiver - holes
    require(holes <= bg and all(i in holes for i in bg if radius[i] < .5),
            "Background inside solid not blanked, or non-background hole")
    require(component(next(iter(holes)), adjacency, holes) == holes, "Multiple background holes")
    require(tags["farfield"] | tags["cylinder"] <= solve, "Physical boundary blanked")

    def neighbors(group):
        return {j for i in group for j in adjacency[i]} - group

    outer = tags["overset"]
    require(receiver & fg == outer | neighbors(outer), "Expected two foreground fringe layers")
    inner = neighbors(holes)
    require(receiver & bg == inner | (neighbors(inner) - holes), "Expected two background fringe layers")
    require(not neighbors(holes) & solve, "Direct edge between SOLVE and HOLE")
    errors = [0.0] * 4
    field = lambda x, y: 1.375 + .5*x - 3.25*y
    for r, row in rows.items():
        require(row.keys() <= (fg if r in bg else bg) & solve, f"Donor not active on opposite grid at {r}")
        require(all(isfinite(w) and 0 <= w <= 1.0+1e-12 for w in row.values()),
                f"Invalid donor weight at {r}")
        require(abs(fsum(row.values()) - 1.0) <= 1e-12, f"Weights do not sum to one at {r}")
        common = set.intersection(*(incidence[d] for d in row))
        require(any(all(orientation(points[a], points[b], points[r]) >= -1e-12
                        for a, b in zip(quads[k], quads[k][1:]+quads[k][:1])) for k in common),
                f"Stencil does not belong to a containing cell at {r}")
        x, y = points[r]
        values = [fsum(row.values()), fsum(w*points[i][0] for i, w in row.items()),
                  fsum(w*points[i][1] for i, w in row.items()),
                  fsum(w*field(*points[i]) for i, w in row.items())]
        for k, (val, ref) in enumerate(zip(values, (1.0, x, y, field(x, y)))):
            errors[k] = max(errors[k], abs(val-ref))
    require(max(errors) < 1e-10, f"Constant or linear reconstruction error: {errors}")
    return dict(holes=len(holes), solve=len(solve), receivers=len(rows),
                background_receivers=len(receiver & bg), foreground_receivers=len(receiver & fg),
                donor_count_histogram=dict(Counter(map(len, rows.values()))),
                max_abs_error=dict(zip(("constant", "x", "y", "linear_field"), errors)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("mesh.su2"))
    parser.add_argument("--assembly", type=Path, default=Path("assembled.dci"))
    parser.add_argument("--mesh-only", action="store_true")
    args = parser.parse_args()
    points, quads, markers = read_mesh(args.mesh)
    result, topo = audit_mesh(points, quads, markers)
    if not args.mesh_only:
        holes, rows = read_assembly(args.assembly, len(points))
        result["assembly"] = audit_assembly(points, quads, topo, holes, rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
