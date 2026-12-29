#!/usr/bin/env python3
"""Reconstruct nodal control areas and check relVol from two independent restart snapshots.

python3 verify_volume_residual.py /path/to/SU2_CFD [--mpi mpiexec.mpich --ranks 4] [--gpu]
"""

import argparse
import csv
import math
import os
from pathlib import Path
from struct import Struct, unpack
import subprocess
import sys
import tempfile

from verify import read_assembly, read_mesh, require

HERE = Path(__file__).resolve().parent
FLOW = {"Rho": "Density", "RhoU": "Momentum_x", "RhoV": "Momentum_y", "RhoE": "Energy"}
EXTRA = {"euler": {}, "rans": {"nu": "Nu_Tilde"}, "sst": {"k": "TKE", "w": "Omega"}}


def control_areas(points, quads):
    # Each vertex gets the triangles from its adjacent edge midpoints to the element center.
    areas = [0.0] * len(points)
    for quad in quads:
        cx, cy = (sum(points[i][k] for i in quad) / 4 for k in (0, 1))
        for i, j in zip(quad, quad[1:] + quad[:1]):
            x, y = points[i]
            u, v = points[j]
            share = abs((u - x) * (cy - y) - (v - y) * (cx - x)) / 4
            areas[i] += share
            areas[j] += share
    require(min(areas) > 0, "Invalid control area")
    return areas


def run(root, command, case, steps, enabled, custom=False, gpu=False):
    work = root / f"{case}_{steps}_{'custom' if custom else int(enabled)}"
    work.mkdir()
    (work / "mesh.su2").symlink_to(root / "mesh.su2")
    cfg = dict(line.split("=", 1) for line in (HERE / f"{case}.cfg").read_text().splitlines()
               if "=" in line and not line.startswith("%"))
    cfg.update(ITER=steps, OUTPUT_FILES="(RESTART)", OUTPUT_WRT_FREQ=steps, WRT_RESTART_COMPACT="NO",
               VOLUME_OUTPUT="(COORDINATES, SOLUTION, RESIDUAL)", OUTPUT_PRECISION=15,
               HISTORY_OUTPUT="(ITER, RMS_RES, AERO_COEFF" + (", RMS_RES_PER_VOLUME)" if enabled else ")"),
               CONV_FILENAME="history", RESTART_FILENAME="restart")
    if gpu:
        # Keep the stagnation point off the cylinder nodes. At zero incidence
        # the direction of roundoff-sized wall shear changes the Buffet metric.
        cfg.update(CUDA_FLOW="YES", ENABLE_CUDA="YES", AOA="0.5")
    if custom:
        cfg["CUSTOM_OUTPUTS"] = ("'rho : Function{RMS_DENSITY_PER_VOLUME}; "
                                 "tke : Function{RMS_TKE_PER_VOLUME}; "
                                 "omega : Function{RMS_DISSIPATION_PER_VOLUME}'")
        cfg["HISTORY_OUTPUT"] = "(ITER, CUSTOM)"
    if case == "euler":
        cfg["TIME_DISCRE_FLOW"] = "EULER_EXPLICIT"
    (work / "run.cfg").write_text("".join(f"{k}= {v}\n" for k, v in cfg.items()))
    with (work / "log").open("w") as log:
        status = subprocess.run([*command, "run.cfg"], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS="1"))
    if status.returncode:
        raise RuntimeError((work / "log").read_text()[-2000:])
    if gpu:
        require("CUDA resident" in (work / "log").read_text(), "Missing resident solver")
    with (work / "history.csv").open() as stream:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(stream, skipinitialspace=True)]
    require(len(rows) == steps, f"Incomplete {case} history")
    return work, rows


def norms(work, areas, fields, history):
    holes, receivers = read_assembly(work / "assembled.dci", len(areas))
    solve = sorted(set(range(len(areas))) - holes - set(receivers))
    with (work / "restart.dat").open("rb") as stream:
        magic, width, count, precision, _ = unpack("=5i", stream.read(20))
        require((magic, count, precision) == (535532, len(areas), 8), "Unexpected restart format")
        names = [stream.read(33).split(b"\0")[0].decode() for _ in range(width)]
        record = Struct(f"={width}d")
        data = [record.unpack(stream.read(record.size)) for _ in areas]
    result = {}
    for label, field in fields.items():
        col = names.index("Residual_" + field)
        rms = math.sqrt(math.fsum(data[i][col]**2 for i in solve) / len(solve))
        require(math.isclose(math.log10(max(rms, 1e-32)), history[f"rms[{label}]"], abs_tol=1e-9),
                f"{work.name} invalid original RMS or SOLVE count for {label}")
        q = math.sqrt(math.fsum((data[i][col] / areas[i])**2 for i in solve) / len(solve))
        result[label] = math.log10(max(q, 1e-32))
    return result


def compare_snapshots(original, last, gpu):
    a, b = [(p / "restart.dat").read_bytes() for p in (original, last)]
    if a == b:
        return
    require(gpu, "CPU snapshot changed when adding the monitor")
    magic, width, count, precision, _ = unpack("=5i", a[:20])
    first = 20 + width * 33
    end = first + 8 * width * count
    require((magic, precision) == (535532, 8) and a[:first] == b[:first] and
            len(a) == len(b) and end <= len(a), "Different GPU snapshot structure")
    doubles = Struct("=d")
    error = max(abs(u - v) / max(1., abs(u)) if math.isfinite(u) and math.isfinite(v) else math.inf
                for (u,), (v,) in zip(doubles.iter_unpack(a[first:end]), doubles.iter_unpack(b[first:end])))
    print(f"GPU max scaled solution and residual change {error:.3g}", flush=True)
    require(error < 1.e-10, "GPU solution or residual changed when adding the monitor")


def check(root, command, gpu=False):
    mesh = root / "mesh.su2"
    subprocess.run([sys.executable, str(HERE / "generate_mesh.py"), "--out", str(mesh)], check=True)
    points, quads, _ = read_mesh(mesh)
    areas = control_areas(points, quads)
    for case, extra in EXTRA.items():
        fields = dict(FLOW, **extra)
        original, base = run(root, command, case, 3, False, gpu=gpu)
        first, start = run(root, command, case, 1, True, gpu=gpu)
        last, history = run(root, command, case, 3, True, gpu=gpu)
        compare_snapshots(original, last, gpu)
        expected = {f"relVol[{key}]" for key in fields}
        require(not any(k.startswith("relVol[") for k in base[0]), "Unexpected default output")
        require(set(history[0]) - set(base[0]) == expected, "Unexpected fields for 2D " + case)
        for a, b in zip(base, history):
            for k in a:
                if a[k] == b[k]:
                    continue
                require(gpu and math.isclose(a[k], b[k], rel_tol=1e-12, abs_tol=1e-12),
                        f"{case} original history changed for {k}: {a[k]} to {b[k]}")
        require(all(history[0][k] == 0 for k in expected), "First iterate must be zero")
        ref = norms(first, areas, fields, start[0])
        end = norms(last, areas, fields, history[-1])
        for key in fields:
            actual = history[-1][f"relVol[{key}]"]
            require(math.isclose(actual, end[key] - ref[key], abs_tol=1e-9),
                    f"{case} {key} expected {end[key] - ref[key]}, got {actual}")
        if case == "sst" and not gpu:
            work, expressions = run(root, command, case, 3, False, custom=True)
            require((work / "restart.dat").read_bytes() == (last / "restart.dat").read_bytes(),
                    "Custom-only SST output changed the solution")
            for key, label in (("rho", "Rho"), ("tke", "k"), ("omega", "w")):
                require(all(math.isclose(row[key], ref[f"relVol[{label}]"], abs_tol=1e-10)
                            for row, ref in zip(expressions, history)), f"Incorrect SST expression {key}")
            print("SST custom-only density, k and omega matched", flush=True)
        print(f"{case} passed for {len(fields)} equations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--mpi")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--gpu", action="store_true", help="Use CUDA_FLOW on the externally selected devices")
    parser.add_argument("--out", type=Path, help="Keep inputs, histories and binary snapshots")
    args = parser.parse_args()
    launcher = [args.mpi, "-n", str(args.ranks)] if args.mpi else []
    if args.out:
        args.out.mkdir()
        check(args.out.resolve(), [*launcher, str(args.exe.resolve())], args.gpu)
    else:
        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder), [*launcher, str(args.exe.resolve())], args.gpu)
