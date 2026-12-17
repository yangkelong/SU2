#!/usr/bin/env python3
"""Check both transported fields after a strict overset SST cylinder run."""

from math import fsum, isfinite, isclose
from pathlib import Path
from struct import unpack

from verify import require


def main():
    with Path("restart_sst.dat").open("rb") as stream:
        magic, width, count, precision, _ = unpack("=5i", stream.read(20))
        require(magic == 535532 and precision == 8, "Expected a double precision SU2 restart")
        names = [stream.read(33).split(b"\0")[0].decode() for _ in range(width)]
        columns = [names.index(field) for field in ("Turb_Kin_Energy", "Omega")]
        data = [unpack(f"={width}d", stream.read(width * precision)) for _ in range(count)]
        require(all(isfinite(row[c]) and row[c] >= 0 for row in data for c in columns), "Invalid SST field")

    with Path("assembled.dci").open() as stream:
        require(stream.readline().split() == ["SU2_DCI", "1"], "Expected a strict interpolation operator")
        points, holes, rows = map(int, stream.readline().split())
        require(points == count and rows == 450, "Unexpected cylinder size or receptor count")
        for _ in range(holes):
            next(stream)
        for _ in range(rows):
            receiver, size, *terms = next(stream).split()
            require(len(terms) == 2 * int(size), "Bad donor list")
            for c in columns:
                expected = fsum(data[int(d)][c] * float(w) for d, w in zip(terms[::2], terms[1::2]))
                require(isclose(expected, data[int(receiver)][c], rel_tol=1e-12, abs_tol=1e-14),
                        f"Incorrect {names[c]} at receiver {receiver}")
    print(f"Verified k and omega at {rows} cylinder receivers.")


if __name__ == "__main__":
    main()
