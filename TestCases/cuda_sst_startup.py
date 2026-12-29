#!/usr/bin/env python3
"""Check resident SST initialization, CPU field output and restart on one visible GPU."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

MARK = "CUDA resident SST startup:"
CONFIG = Path(__file__).resolve().parents[1] / "QuickStart" / "rans_sst_box_cuda.cfg"


def run(root, solver, mode, restart=None, device="1", engine=False):
    work = root / ((mode or "DEFAULT") + ("_restart" if restart else ""))
    work = work.with_name(work.name + "_" + device + ("_intake" if engine else ""))
    work.mkdir()
    cfg = CONFIG.read_text().replace("(RESTART_ASCII)", "(RESTART, RESTART_ASCII)")
    cfg += "\nWRT_RESTART_COMPACT= NO\nOUTPUT_WRT_FREQ= 10\n"
    cfg += "VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE, RESIDUAL, LIMITER)\n"
    if engine:
        cfg += "\nSUBSONIC_ENGINE= YES\nSUBSONIC_ENGINE_VALUES= (0.45, 4.0, 2.0, 101325, 288.15)\n"
        cfg += "SUBSONIC_ENGINE_CYL= (0.25, 0.4, 0.3, 0.75, 0.4, 0.3, 0.15)\n"
    if restart:
        cfg += "RESTART_SOL= YES\nSOLUTION_FILENAME= initial\n"
        (work / "initial.dat").write_bytes(restart.read_bytes())
    (work / "run.cfg").write_text(cfg)
    env = dict(os.environ, SU2_CUDA_GPUS="1", SU2_CUDA_DEVICE_MESH=device,
               SU2_CUDA_MESH_POINTS="GPU", SU2_CUDA_MESH_VOLUME="1")
    env.pop("SU2_CUDA_AMGX", None)
    env.pop("SU2_CUDA_LU_SGS", None)
    if mode is None:
        env.pop("SU2_CUDA_WALL_DISTANCE", None)
    else:
        env["SU2_CUDA_WALL_DISTANCE"] = mode
    proc = subprocess.run([solver, "-t", "2", "run.cfg"], env=env, cwd=work, timeout=120,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode or "Exit Success" not in proc.stdout:
        raise RuntimeError(proc.stdout[-3000:])
    slim = (mode in (None, "CUBQL") and restart is None and not engine)
    if ("solver reused resident geometry" in proc.stdout) != (device != "0"):
        raise AssertionError(f"Unexpected geometry path for {work.name}")
    state = "per-node upload" if engine or restart else "uniform broadcast"
    if f"CUDA initial state: {state}." not in proc.stdout:
        raise AssertionError(f"Unexpected initial state for {work.name}")
    if (MARK in proc.stdout) != slim or (slim and "use edge coloring." in proc.stdout):
        raise AssertionError(f"Wrong initialization path for {work.name}")
    if not (work / "restart_flow.dat").stat().st_size:
        raise AssertionError("Empty restart")
    return work


def compare(a, b, filename):
    def rows(folder):
        with (folder / filename).open() as stream:
            reader = csv.reader(stream, skipinitialspace=True)
            keys = [k.strip().strip('"') for k in next(reader)]
            data = [list(map(float, row)) for row in reader if row]
        return keys, data
    keys, ref = rows(a)
    cols, test = rows(b)
    if keys != cols or not ref or len(ref) != len(test):
        raise AssertionError(f"Incomplete {filename}")
    if filename == "history.csv" and len(ref) != 20:
        raise AssertionError("Expected 20 steps")
    for i, (left, right) in enumerate(zip(ref, test)):
        if len(left) != len(keys) or len(right) != len(keys):
            raise AssertionError(f"Truncated {filename}")
        for name, x, y in zip(keys, left, right):
            if name == "FlowIterTime(s)":
                continue
            if not (math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-11)):
                raise AssertionError(f"{filename} row {i}, {name}: {x} vs {y}")
    print(f"PASS {a.name} / {b.name} {filename}, {len(ref)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    solver = parser.parse_args().solver.resolve(strict=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint = None
        for _ in range(2):
            ref = run(root, solver, "ADT", checkpoint)
            test = run(root, solver, "CUBQL", checkpoint)
            default = run(root, solver, None, checkpoint)
            off = run(root, solver, "CUBQL", checkpoint, device="0")
            for filename in ("history.csv", "restart_flow.csv"):
                compare(off, test, filename)
                compare(ref, test, filename)
                compare(ref, default, filename)
                compare(test, default, filename)
            checkpoint = test / "restart_flow.dat"
        nonuniform = run(root, solver, "CUBQL", device="VERIFY", engine=True)
        control = run(root, solver, "CUBQL", device="0", engine=True)
        for filename in ("history.csv", "restart_flow.csv"):
            compare(control, nonuniform, filename)
        with (nonuniform / "history.csv").open() as f, (root / "CUBQL_1" / "history.csv").open() as g:
            def density(stream):
                row = next(csv.DictReader(stream, skipinitialspace=True))
                return float(next(value for key, value in row.items() if key.strip() == "rms[Rho]"))
            if math.isclose(density(f), density(g), abs_tol=1e-10):
                raise AssertionError("Local engine initialization had no effect on the first residual")


if __name__ == "__main__":
    main()
