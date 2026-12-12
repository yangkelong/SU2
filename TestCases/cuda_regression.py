#!/usr/bin/env python3
"""Check a double-precision CUDA build of SU2_CFD on the QuickStart airfoil."""

import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


QUICKSTART = Path(__file__).resolve().parents[1] / "QuickStart"
STEPS = 8
FIELDS = ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "CL", "CD", "LinSolRes",
          "Linear_Solver_Iterations")


def read_history(path, case):
    with path.open(newline="") as stream:
        # SU2 pads even the quoted names with spaces.
        reader = csv.reader(stream, skipinitialspace=True)
        header = [name.strip() for name in next(reader)]
        rows = [dict(zip(header, map(float, row))) for row in reader if row]

    if len(rows) != STEPS:
        raise RuntimeError(f"{case} wrote {len(rows)} rows, expected {STEPS}")
    for step, row in enumerate(rows):
        if row["Inner_Iter"] != step or row["Linear_Solver_Iterations"] <= 0:
            raise RuntimeError(f"{case} invalid iteration counts at step {step}")
        for field in FIELDS:
            if not math.isfinite(row[field]):
                raise RuntimeError(f"{case} non-finite {field} at step {step}")
    return rows


def run_case(command, cuda, preconditioner="JACOBI", hide_device=False):
    case = ("GPU" if cuda else "CPU") + " " + preconditioner
    options = {
        "ENABLE_CUDA": "YES" if cuda else "NO",
        "ITER": STEPS,
        "MGLEVEL": 0,
        "CFL_NUMBER": 1,
        "LINEAR_SOLVER": "FGMRES",
        "LINEAR_SOLVER_PREC": preconditioner,
        "OUTPUT_FILES": "NONE",
        "HISTORY_OUTPUT": "(ITER, RMS_RES, AERO_COEFF, LINSOL)",
    }
    source = (QUICKSTART / "inv_NACA0012.cfg").read_text().splitlines()
    lines = [line for line in source if line.partition("=")[0].strip() not in options]
    lines.extend(f"{key}= {value}" for key, value in options.items())
    env = os.environ.copy()
    if not cuda or hide_device:
        env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        shutil.copy(QUICKSTART / "mesh_NACA0012_inv.su2", work)
        (work / "run.cfg").write_text("\n".join(lines) + "\n")
        result = subprocess.run(command, cwd=work, env=env, text=True, timeout=120,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if hide_device:
            if result.returncode == 0 or "ENABLE_CUDA= YES requires a visible CUDA device" not in result.stdout:
                raise RuntimeError(f"Expected a missing CUDA device error\n{result.stdout}")
            print("PASS  CUDA requested with all devices hidden")
            return

        if result.returncode or ("CUDA linear solver on device" in result.stdout) != cuda:
            raise RuntimeError(f"{case} failed or used the wrong backend\n{result.stdout}")
        return read_history(work / "history.csv", case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path, help="path to SU2_CFD")
    parser.add_argument("--threads", type=int, default=1, help="OpenMP threads per run")
    args = parser.parse_args()
    command = [str(args.solver.resolve()), "-t", str(args.threads), "run.cfg"]

    cpu = run_case(command, cuda=False)
    run_case(command, cuda=True, hide_device=True)
    gpu = run_case(command, cuda=True)
    for step, (ref, actual) in enumerate(zip(cpu, gpu)):
        for field in FIELDS:
            if not math.isclose(ref[field], actual[field], rel_tol=1e-8, abs_tol=1e-9):
                raise RuntimeError(f"Step {step} {field} mismatch, CPU {ref[field]}, GPU {actual[field]}")
    print(f"PASS  CPU and GPU FGMRES/JACOBI agree over {STEPS} steps")

    # The GPU uses an iterative ILU factorization, so its history can differ.
    run_case(command, cuda=True, preconditioner="ILU")
    print(f"PASS  GPU FGMRES/ILU produced {STEPS} finite steps")


if __name__ == "__main__":
    main()
