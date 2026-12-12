#!/usr/bin/env python3
"""Check the device-resident Euler solver against SU2's CPU solver in double precision."""

import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

QUICKSTART = Path(__file__).resolve().parents[1] / "QuickStart"
STEPS = 20
BOX_SIZE = (13, 9, 7)
HISTORY = ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "CL", "CD", "CMz")
CONSERVATIVE = ("Density", "Momentum_x", "Momentum_y", "Energy")


def read_csv(path, index, count):
    with path.open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        fields = [field.strip() for field in next(reader)]
        rows = [dict(zip(fields, map(float, row))) for row in reader if row]
    if len(rows) != count or any(row[index] != i for i, row in enumerate(rows)):
        raise RuntimeError(f"Expected {count} consecutive {index} values in {path.name}")
    return rows


def run(solver, scheme, cuda, box=False, muscl=False, limit=5, tolerance=1e-12):
    mode = "YES" if cuda else "NO"
    options = {
        "SOLVER": "EULER",
        "TIME_DISCRE_FLOW": scheme,
        "CONV_NUM_METHOD_FLOW": "ROE",
        "MUSCL_FLOW": "YES" if muscl else "NO",
        "MGLEVEL": 0,
        "CFL_NUMBER": 0.4,
        "CFL_ADAPT": "NO",
        "ITER": STEPS,
        "LINEAR_SOLVER": "FGMRES",
        "LINEAR_SOLVER_PREC": "JACOBI",
        "LINEAR_SOLVER_ITER": limit,
        "LINEAR_SOLVER_ERROR": tolerance,
        "ENABLE_CUDA": mode,
        "CUDA_FLOW": mode,
        "HISTORY_OUTPUT": "(ITER, RMS_RES, AERO_COEFF, LINSOL)",
        "OUTPUT_FILES": "(RESTART_ASCII)",
    }
    if box:
        # Oblique freestream at the lower wall exercises all three momentum equations.
        source = []
        options.update({
            "MESH_FORMAT": "BOX",
            "MESH_BOX_SIZE": BOX_SIZE,
            "MESH_BOX_LENGTH": "(1.0, 0.8, 0.6)",
            "MARKER_EULER": "(z_minus)",
            "MARKER_FAR": "(x_minus, x_plus, y_minus, y_plus, z_plus)",
            "MARKER_MONITORING": "(z_minus)",
            "MACH_NUMBER": 0.5,
            "AOA": 4.0,
            "SIDESLIP_ANGLE": 2.0,
            "REF_AREA": 0.8,
            "RESTART_FILENAME": "restart_flow",
        })
    else:
        source = (QUICKSTART / "inv_NACA0012.cfg").read_text().splitlines()
    lines = [line for line in source if line.partition("=")[0].strip() not in options]
    lines.extend(f"{key}= {value}" for key, value in options.items())
    env = os.environ.copy()
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        if not box:
            shutil.copy(QUICKSTART / "mesh_NACA0012_inv.su2", work)
        (work / "run.cfg").write_text("\n".join(lines) + "\n")
        result = subprocess.run([str(solver), "-t", "1", "run.cfg"], cwd=work, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        if muscl:
            if result.returncode == 0 or "CUDA_FLOW" not in result.stdout:
                raise RuntimeError(f"Expected CUDA_FLOW to reject MUSCL_FLOW= YES\n{result.stdout}")
            print("PASS  CUDA_FLOW rejects MUSCL_FLOW= YES")
            return
        if result.returncode or ("CUDA resident Euler" in result.stdout) != cuda:
            raise RuntimeError(f"{scheme} CUDA_FLOW={mode} failed or used the wrong backend\n{result.stdout}")

        history = read_csv(work / "history.csv", "Inner_Iter", STEPS)
        iters = limit if scheme == "EULER_IMPLICIT" else 0
        if tolerance <= 1e-12 and any(row["Linear_Solver_Iterations"] != iters for row in history):
            raise RuntimeError(f"Expected {iters} linear iterations per step for {scheme} CUDA_FLOW={mode}")
        if box and abs(history[-1]["CL"]) < 1e-6:
            raise RuntimeError(f"Expected nonzero lift on the box wall for {scheme} CUDA_FLOW={mode}")
        points = math.prod(BOX_SIZE) if box else 5233
        return history, read_csv(work / "restart_flow.csv", "PointID", points)


def compare(cpu, gpu, fields):
    errors = []
    for name in fields:
        max_diff = 0.0
        for i, (ref, actual) in enumerate(zip(cpu, gpu)):
            a, b = ref[name], actual[name]
            if not (math.isfinite(a) and math.isfinite(b)):
                raise RuntimeError(f"{name} at index {i} is nonfinite, CPU {a}, GPU {b}")
            # History stores log10(RMS). Compare the physical norm so roundoff in
            # the initially uniform box does not become a large logarithmic error.
            residual = name.startswith("rms[")
            if residual:
                a, b = 10**a, 10**b
            if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-14 if residual else 1e-9):
                raise RuntimeError(f"{name} at index {i} differs, CPU {a}, GPU {b}")
            max_diff = max(max_diff, abs(a - b))
        errors.append(f"{name}={max_diff:.3g}")
    print("  Max absolute differences  " + "  ".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path, help="path to the CUDA-enabled SU2_CFD")
    solver = parser.parse_args().solver.resolve()
    for box in (False, True):
        case = "3D box" if box else "2D NACA0012"
        fields = HISTORY + ("rms[RhoW]", "CMx", "CMy", "CFz", "CSF") if box else HISTORY
        variables = CONSERVATIVE + ("Momentum_z",) if box else CONSERVATIVE
        for scheme in ("EULER_EXPLICIT", "EULER_IMPLICIT"):
            print(f"Checking {case} {scheme}")
            cpu_history, cpu_restart = run(solver, scheme, cuda=False, box=box)
            gpu_history, gpu_restart = run(solver, scheme, cuda=True, box=box)
            compare(cpu_history, gpu_history, fields)
            compare(cpu_restart, gpu_restart, variables)
            print(f"PASS  {case} {scheme} matched all {STEPS} steps and {len(cpu_restart)} restart points")
    # Exercise reorthogonalization and the device-side early exit in the captured graph.
    cpu, ref = run(solver, "EULER_IMPLICIT", cuda=False, limit=12, tolerance=1e-8)
    gpu, actual = run(solver, "EULER_IMPLICIT", cuda=True, limit=12, tolerance=1e-8)
    compare(cpu, gpu, HISTORY + ("Linear_Solver_Iterations", "LinSolRes"))
    compare(ref, actual, CONSERVATIVE)
    if not any(5 < row["Linear_Solver_Iterations"] < 12 for row in gpu):
        raise RuntimeError("Expected FGMRES to converge after reorthogonalization before its limit")
    print("PASS  FGMRES reorthogonalization and early convergence")
    run(solver, "EULER_EXPLICIT", cuda=True, muscl=True)


if __name__ == "__main__":
    main()
