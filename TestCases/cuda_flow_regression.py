#!/usr/bin/env python3
"""Check the device-resident flow solvers against SU2's CPU solver in double precision."""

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


def run(solver, scheme, cuda, box=False, muscl=False, reject=False, limit=5, tolerance=1e-12):
    mode = "YES" if cuda else "NO"
    options = {
        "SOLVER": "EULER",
        "TIME_DISCRE_FLOW": scheme,
        "CONV_NUM_METHOD_FLOW": "ROE",
        "MUSCL_FLOW": "YES" if muscl else "NO",
        "NUM_METHOD_GRAD": "GREEN_GAUSS",
        "SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN_WANG" if reject else ("NONE" if box else "VAN_ALBADA_EDGE"),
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
        if reject:
            if result.returncode == 0 or "CUDA_FLOW MUSCL requires" not in result.stdout:
                raise RuntimeError(f"Expected CUDA_FLOW to reject unsupported limiter\n{result.stdout}")
            print("PASS  CUDA_FLOW rejects unsupported MUSCL limiter")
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


def transport_case(solver, name, backend, box, cuda, overrides):
    """Use a common 3D smoke test or map the same options to the 2D airfoil."""
    config = (QUICKSTART / f"{name}_box_cuda.cfg").read_text()
    options = {}
    for line in config.splitlines():
        key, _, value = line.partition("%")[0].partition("=")
        if key.strip():
            options[key.strip()] = value.strip()
    options.update(overrides)
    options["ENABLE_CUDA"] = options["CUDA_FLOW"] = "YES" if cuda else "NO"
    if not box:
        for key in list(options):
            if key.startswith(("MARKER_", "MESH_")) or key == "SIDESLIP_ANGLE":
                del options[key]
        options.update(MESH_FILENAME="mesh_NACA0012_inv.su2", MARKER_FAR="(farfield)",
                       MARKER_MONITORING="(airfoil)")
        if name == "inc_euler":
            options.update(MARKER_EULER="(airfoil)", INC_VELOCITY_INIT="(1.0, 0.05, 0.0)")
        else:
            options.update(MARKER_HEATFLUX="(airfoil, 0.0)", REYNOLDS_NUMBER="50000", CFL_NUMBER="0.1")
    env = os.environ.copy()
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        if not box:
            shutil.copy(QUICKSTART / options["MESH_FILENAME"], work)
        (work / "run.cfg").write_text("".join(f"{k}= {v}\n" for k, v in options.items()))
        result = subprocess.run([str(solver), "-t", "1", "run.cfg"], cwd=work, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        if result.returncode or (f"CUDA resident {backend} (" in result.stdout) != cuda:
            raise RuntimeError(f"{name} failed or used the wrong backend\n{result.stdout}")
        history = read_csv(work / "history.csv", "Inner_Iter", STEPS)
        if not all(row["FlowIterTime(s)"] > 0 for row in history):
            raise RuntimeError("Invalid flow iteration time")
        restart = read_csv(work / "restart_flow.csv", "PointID", math.prod(BOX_SIZE) if box else 5233)
        if options["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT":
            counts = ["Linear_Solver_Iterations"]
            if name.startswith("rans_"):
                counts.append("LinSolIterTurb")
            if any(row[k] < 1 for row in history for k in counts):
                raise RuntimeError(f"Missing implicit solve for {name}")
        if name in ("species", "rans_sa", "rans_sst"):
            fields = {"species": ("Species_0", "Species_1"), "rans_sa": ("Nu_Tilde",),
                      "rans_sst": ("Turb_Kin_Energy", "Omega")}[name]
            for key in fields:
                values = [row[key] for row in restart]
                if min(values) < 0 or max(values) - min(values) < 1e-10:
                    raise RuntimeError(f"Negative or uniform {key} field")
        return history, restart


def check_transport(solver):
    implicit = dict(TIME_DISCRE_FLOW="EULER_IMPLICIT", LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI",
                    LINEAR_SOLVER_ITER=6, LINEAR_SOLVER_ERROR="1E-6", MUSCL_FLOW="YES",
                    SLOPE_LIMITER_FLOW="NONE", HISTORY_OUTPUT="(ITER, FLOW_ITER_TIME, RMS_RES, LINSOL, AERO_COEFF)")
    sa = dict(implicit, TIME_DISCRE_TURB="EULER_IMPLICIT", MUSCL_TURB="YES", SLOPE_LIMITER_TURB="NONE",
              MUSCL_KAPPA_FLOW=0.25, MUSCL_KAPPA_TURB=0.25, USE_ACCURATE_TURB_JACOBIANS="YES")
    early_sst = dict(SST_OPTIONS="V1994m", TIME_DISCRE_FLOW="EULER_EXPLICIT", TIME_DISCRE_TURB="EULER_EXPLICIT",
                     MUSCL_FLOW="NO", MUSCL_TURB="NO", HISTORY_OUTPUT="(ITER, FLOW_ITER_TIME, RMS_RES, AERO_COEFF)")
    cases = [
        ("inc_euler", "INC_EULER", {}), ("species", "NAVIER_STOKES+SPECIES", {}),
        ("navier_stokes", "NAVIER_STOKES", {}), ("navier_stokes", "NAVIER_STOKES", implicit),
        ("rans_sa", "RANS-SA", {}), ("rans_sa", "RANS-SA", sa),
        ("rans_sst", "RANS-SST", early_sst), ("rans_sst", "RANS-SST", {}),
    ]
    for name, backend, overrides in cases:
        for box in (False, True):
            cpu, ref = transport_case(solver, name, backend, box, False, overrides)
            gpu, actual = transport_case(solver, name, backend, box, True, overrides)
            fields = [k for k in cpu[0] if k != "FlowIterTime(s)"]
            compare(cpu, gpu, fields)
            compare(ref, actual, list(ref[0]))
            mode = "implicit" if "Linear_Solver_Iterations" in cpu[0] else "explicit"
            print(f"PASS  {backend} {mode} {3 if box else 2}D matched {STEPS} steps and {len(ref)} points")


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
    for box, scheme in ((False, "EULER_EXPLICIT"), (True, "EULER_IMPLICIT")):
        cpu, ref = run(solver, scheme, cuda=False, box=box, muscl=True)
        gpu, actual = run(solver, scheme, cuda=True, box=box, muscl=True)
        compare(cpu, gpu, HISTORY + (("rms[RhoW]", "LinSolRes") if box else ()))
        compare(ref, actual, list(ref[0]))
        print(f"PASS  {scheme} MUSCL {3 if box else 2}D")
    run(solver, "EULER_EXPLICIT", cuda=True, muscl=True, reject=True)
    check_transport(solver)


if __name__ == "__main__":
    main()
