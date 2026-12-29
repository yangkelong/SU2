#!/usr/bin/env python3
"""Check each mesh initialization path against SU2's CPU geometry on one visible GPU."""

import argparse
import csv
from itertools import combinations, product
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


SWITCHES = {
    "SU2_CUDA_FAST_MESH": "reusing single-rank geometry.",
    "SU2_CUDA_MESH_FACES": "matched element faces.",
    "SU2_CUDA_MESH_VOLUME": "computed dual volumes and quality.",
}
METRICS = ("Orthogonality Angle (deg.)", "CV Face Area Aspect Ratio", "CV Sub-Volume Ratio", "CV Volume")
COUNTS = ("Linear_Solver_Iterations", "LinSolIterTurb")


def run(executable, config, flags, backend="0", resident="1", schedule="LEVEL", amgx=False, split=False):
    env = dict(os.environ, SU2_CUDA_MESH_POINTS=backend, SU2_CUDA_GPUS="1", SU2_CUDA_LU_SGS=schedule,
               SU2_CUDA_DEVICE_MESH=resident)
    env.pop("SU2_CUDA_AMGX", None)
    if amgx:
        env["SU2_CUDA_AMGX"] = "AMG"
    env.update({name: "1" if name in flags else "0" for name in SWITCHES})
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        if split:
            config, slots = split_markers(path, config)
        (path / "run.cfg").write_text(config)
        proc = subprocess.run([executable, "-t", "2", "run.cfg"], cwd=tmp, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if proc.returncode or "Exit Success" not in proc.stdout:
            raise RuntimeError(f"SU2_CFD exit={proc.returncode}, {flags}, points={backend}, resident={resident}, "
                               f"schedule={schedule}, amgx={amgx}, split={split}\n{proc.stdout[-3000:]}")
        for name, message in SWITCHES.items():
            if ("CUDA mesh: " + message in proc.stdout) != (name in flags):
                raise RuntimeError(f"Unexpected path for {flags}: {message}")
        reused = "CUDA mesh: reusing physical boundaries without MPI exchange." in proc.stdout
        if reused != ("SU2_CUDA_FAST_MESH" in flags):
            raise RuntimeError(f"Unexpected single-rank boundary path for {flags}")
        for candidate in ("CPU", "GPU"):
            active = f"CUDA mesh: {candidate} point CSR, permuting rows during RCM." in proc.stdout
            if active != (backend == candidate):
                raise RuntimeError(f"Unexpected point CSR path for {flags}, requested {backend}")
        if amgx and "CUDA AmgX flow FGMRES/AMG" not in proc.stdout:
            raise AssertionError("AmgX backend not selected")
        active = (backend != "0" and "SU2_CUDA_MESH_VOLUME" in flags and resident != "0"
                  and schedule != "LINE" and not amgx)
        if split and active and f" {slots} sparse normal slots." not in proc.stdout:
            raise AssertionError("Wrong sparse boundary allocation")
        for marker in ("resident orientation checks", "resident edge topology", "sparse normal slots",
                       "solver reused resident geometry"):
            if (marker in proc.stdout) != active:
                raise AssertionError(f"Wrong DeviceMesh path for {flags}, {backend}, {resident}, {schedule}: {marker}")
        if ("verified resident RCM rows" in proc.stdout) != (active and resident == "VERIFY"):
            raise AssertionError("Unexpected DeviceMesh verification mode")
        quality = {}
        for line in proc.stdout.splitlines():
            fields = [v.strip() for v in line.strip("|").split("|")]
            if fields[0] in METRICS:
                quality[fields[0]] = tuple(map(float, fields[1:]))
        if set(quality) != set(METRICS) or any(len(bounds) != 2 for bounds in quality.values()):
            raise RuntimeError(f"Missing mesh quality output for {flags}")
        with (path / "history.csv").open() as stream:
            rows = csv.DictReader(stream, skipinitialspace=True)
            history = [{k.strip(): float(v) for k, v in row.items()} for row in rows]
    if len(history) != 20:
        raise RuntimeError(f"Incomplete SST history for {flags}")
    return quality, history


def split_markers(path, config):
    """A separate marker for each far-field face tests corner ownership and sparse allocation."""
    n = 6
    points = [(i, j, k) for k, j, i in product(range(n + 1), repeat=3)]

    def node(i, j, k):
        return i + (n + 1) * (j + (n + 1) * k)

    cells, wall, far = [], [], []
    for k, j, i in product(range(n), repeat=3):
        cell = [node(i+x, j+y, k+z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
        cells.append("12 " + " ".join(map(str, cell)))
        for active, face in ((k == 0, (0, 1, 2, 3)), (k == n-1, (4, 7, 6, 5)),
                             (i == 0, (0, 3, 7, 4)), (i == n-1, (1, 5, 6, 2)),
                             (j == 0, (0, 4, 5, 1)), (j == n-1, (3, 2, 6, 7))):
            if active:
                target = wall if face == (0, 1, 2, 3) else far
                target.append("9 " + " ".join(str(cell[a]) for a in face))
    tags = [f"f{i}" for i in range(len(far))]
    lines = ["NDIME= 3", f"NELEM= {len(cells)}", *cells, f"NPOIN= {len(points)}"]
    lines.extend(f"{i/n} {j/n} {k/n} {idx}" for idx, (i, j, k) in enumerate(points))
    lines.extend([f"NMARK= {1+len(tags)}", "MARKER_TAG= z_minus", f"MARKER_ELEMS= {len(wall)}", *wall])
    for tag, face in zip(tags, far):
        lines.extend([f"MARKER_TAG= {tag}", "MARKER_ELEMS= 1", face])
    (path / "split.su2").write_text("\n".join(lines) + "\n")
    cfg = [line for line in config.splitlines() if not line.startswith(("MESH_", "MARKER_FAR"))]
    cfg += ["MESH_FORMAT= SU2", "MESH_FILENAME= split.su2", "MARKER_FAR= (" + ", ".join(tags) + ")"]
    return "\n".join(cfg) + "\n", (n + 1)**2 + 4 * len(far)


def compare(quality, history, metrics, rows, flags):
    for name in METRICS:
        for ref, actual in zip(quality[name], metrics[name]):
            if not math.isclose(ref, actual, rel_tol=1e-6, abs_tol=1e-10):
                raise ValueError(f"{flags} {name}: {actual} vs {ref}")
    for step, (ref, row) in enumerate(zip(history, rows)):
        for key in (*COUNTS, "rms[Rho]", "rms[k]", "rms[w]", "CL", "CD"):
            tol = 0 if key in COUNTS else 1e-9
            if not math.isfinite(row[key]) or not math.isclose(row[key], ref[key], abs_tol=tol, rel_tol=tol):
                raise ValueError(f"{flags} step {step}, {key}: {row[key]} vs {ref[key]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--amgx", action="store_true", help="Also check a CUDA build with MPI and AmgX")
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    config = (Path(__file__).resolve().parents[1] / "QuickStart/rans_sst_box_cuda.cfg").read_text()
    config = config.replace("OUTPUT_FILES= (RESTART_ASCII)", "OUTPUT_FILES= (NONE)")
    config = config.replace("LINEAR_SOLVER_PREC= JACOBI", "LINEAR_SOLVER_PREC= LU_SGS")
    quality, history = run(solver, config, ())
    variants = [(group, "0") for count in range(1, len(SWITCHES) + 1) for group in combinations(SWITCHES, count)]
    variants.extend((group, backend) for group in ((), tuple(SWITCHES)) for backend in ("CPU", "GPU"))
    variants = [(flags, backend, "1") for flags, backend in variants]
    variants.extend((tuple(SWITCHES), "GPU", mode) for mode in ("0", "VERIFY"))
    for flags, backend, resident in variants:
        metrics, rows = run(solver, config, flags, backend, resident)
        compare(quality, history, metrics, rows, flags)
        print(f"PASS {flags}, points={backend}, resident={resident}: 4 quality metrics and 20 SST steps")

    base_q, base_h = run(solver, config, tuple(SWITCHES), "GPU", "0", split=True)
    test_q, test_h = run(solver, config, tuple(SWITCHES), "GPU", "VERIFY", split=True)
    compare(base_q, base_h, test_q, test_h, "split markers")
    print("PASS 181 markers, 769 sparse normals, 20 SST steps")
    run(solver, config, tuple(SWITCHES), "GPU", "1", "LINE")
    print("PASS LINE skips DeviceMesh")
    if args.amgx:
        amgx_config = config.replace("LINEAR_SOLVER_PREC= LU_SGS", "LINEAR_SOLVER_PREC= JACOBI")
        run(solver, amgx_config, tuple(SWITCHES), "GPU", amgx=True)
        print("PASS AmgX skips DeviceMesh")


if __name__ == "__main__":
    main()
