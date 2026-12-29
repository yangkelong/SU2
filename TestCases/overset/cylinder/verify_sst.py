#!/usr/bin/env python3
"""Check both transported fields after a strict overset SST cylinder run."""

from math import fsum, isclose, isfinite
from pathlib import Path
from struct import Struct, unpack

from verify import audit_assembly, audit_mesh, read_assembly, read_mesh, require


# Native SST bounds for the cylinder's V2003m model without DIMENSIONLESS_LIMIT.
FIELDS = (("Turb_Kin_Energy", 1e-10, 1e10), ("Omega", 1e-4, 1e15))


def read_sst(path, points, wall):
    data = []
    with path.open("rb") as stream:
        magic, width, count, precision, _ = unpack("=5i", stream.read(20))
        require(magic == 535532 and precision == 8, "Expected a double precision SU2 restart")
        require(count == len(points), "Restart and mesh point counts differ")
        names = [stream.read(33).split(b"\0")[0].decode() for _ in range(width)]
        require(len(set(names)) == width, "Duplicate restart field")
        x, y = names.index("x"), names.index("y")
        columns = [names.index(name) for name, _, _ in FIELDS]
        record = Struct(f"={width}d")
        for i, (px, py) in enumerate(points):
            row = record.unpack(stream.read(record.size))
            require(isclose(row[x], px, rel_tol=1e-13, abs_tol=1e-14) and
                    isclose(row[y], py, rel_tol=1e-13, abs_tol=1e-14), f"Restart coordinate mismatch at {i}")
            values = tuple(row[c] for c in columns)
            for value, (name, lower, upper) in zip(values, FIELDS):
                # The resolved wall prescribes k=0. The implicit update can clip it to the floor.
                if i in wall and name == "Turb_Kin_Energy":
                    require(value in (0.0, lower), f"Invalid wall k at {i}: {value}")
                else:
                    require(isfinite(value) and lower <= value <= upper, f"Invalid {name} at {i}: {value}")
            data.append(values)
    return data


def main():
    mesh = Path("mesh.su2")
    if mesh.exists():
        points, quads, markers = read_mesh(mesh)
    else:
        # Also support archived restart/DCI pairs from the standard cylinder.
        from generate_mesh import generate
        points, quads, markers = generate()
    _, topology = audit_mesh(points, quads, markers)
    holes, rows = read_assembly(Path("assembled.dci"), len(points))
    stats = audit_assembly(points, quads, topology, holes, rows)
    require((stats["holes"], stats["background_receivers"], stats["foreground_receivers"]) == (837, 194, 256),
            "Unexpected cylinder hole or receiver counts")

    # The strict cylinder audit requires every physical wall point to remain active.
    data = read_sst(Path("restart_sst.dat"), points, {a for a, _ in markers["cylinder"]})
    for receiver, donors in rows.items():
        for c, (name, lower, upper) in enumerate(FIELDS):
            expected = fsum(data[d][c] * w for d, w in donors.items())
            expected = min(upper, max(lower, expected))
            require(isclose(expected, data[receiver][c], rel_tol=1e-12, abs_tol=1e-14),
                    f"Incorrect {name} at receiver {receiver}")
    print(f"Verified k and omega at {len(rows)} cylinder receivers.")


if __name__ == "__main__":
    main()
