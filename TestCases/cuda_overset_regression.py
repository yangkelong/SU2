#!/usr/bin/env python3
"""Single-process Roe overset checks. Set CUDA_VISIBLE_DEVICES outside this script.

Run e.g. python3 cuda_overset_regression.py --solver /path/to/SU2_CFD --out newdir --amgx
CPU and GPU Jacobi each generate their own DCI. Other GPU preconditioners
read the CPU connectivity and solve the same implicit SST problem.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

CYL = Path(__file__).resolve().parent / "overset" / "cylinder"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CYL))
from verify import audit_assembly, audit_mesh, read_assembly, read_mesh, require


def execute(cmd, work, env, log):
    with (work / log).open("w") as stream:
        result = subprocess.run(cmd, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=240)
    require(result.returncode == 0, f"Command failed: see {work / log}")
    return (work / log).read_text(errors="replace")


def backend(log, gpu, name):
    require("Exit Success" in log and "OVERSET_DCI_VERIFY PASS epochs=2" in log, "Missing CPU DCI verification")
    require(("CUDA resident" in log) == gpu, "Unexpected flow backend")
    if gpu:
        require("CUDA OVERSET_DCI_VERIFY PASS" in log and "CUDA overset:" in log, "Missing device DCI verification")
        require("ROE, implicit FGMRES/" + name in log, "Unexpected preconditioner: " + name)
        if name == "AmgX AMG":
            require("AmgX SST turbulence FGMRES/AMG" in log, "Expected SST on AmgX")


def restart(path, n):
    with path.open("rb") as f:
        magic, width, count, precision, _ = struct.unpack("=5i", f.read(20))
        require((magic, count, precision) == (535532, n, 8), "Bad restart header")
        names = [f.read(33).split(b"\0")[0].decode() for _ in range(width)]
        data = list(struct.iter_unpack(f"={width}d", f.read(8 * n * width)))
    require(len(data) == n and all(math.isfinite(x) for row in data for x in row), "Invalid restart values")
    return names, data


def check_constraints(names, data, holes, rows):
    # The generated cylinder has a uniform freestream start, no wall
    # receptors, positive interpolation weights and no donor chains.
    require((len(holes), len(rows)) == (837, 450), "Expected two receiver layers")
    for k, field in enumerate(names):
        if field in ("x", "y"):
            continue
        require(len({data[p][k] for p in holes}) == 1, "Nonuniform frozen holes in " + field)
        for r, donors in rows.items():
            expected = math.fsum(data[d][k] * w for d, w in donors.items())
            require(math.isclose(data[r][k], expected, rel_tol=1.e-12, abs_tol=1.e-14),
                    f"Incorrect {field} at receiver {r}")


def history(path):
    with path.open() as f:
        reader = csv.reader(f, skipinitialspace=True)
        labels = [name.strip() for name in next(reader)]
        data = [[float(x) for x in row] for row in reader]
    require(len(data) == 3 and all(math.isfinite(x) for row in data for x in row), "Invalid history")
    # First-step momentum residuals may be at round-off before log10.
    fields = ["rms[Rho]", "CL", "CD"] + [s for s in ("rms[nu]", "rms[k]", "rms[w]") if s in labels]
    return {name: [row[labels.index(name)] for row in data] for name in fields}


def wall(solver, root, gpu, env):
    # The existing test reads its template beside __file__. Isolate its
    # template so the original CPU fixture remains untouched.
    work = root / ("wall-gpu" if gpu else "wall-cpu")
    work.mkdir()
    for name in ("verify_sst_wall.py", "verify.py"):
        shutil.copyfile(CYL / name, work / name)
    flag = "YES" if gpu else "NO"
    cfg = (CYL / "sst.cfg").read_text().replace("LINEAR_SOLVER_PREC= LU_SGS", "LINEAR_SOLVER_PREC= JACOBI")
    (work / "sst.cfg").write_text(cfg + f"\nENABLE_CUDA= {flag}\nCUDA_FLOW= {flag}\n")
    execute([sys.executable, "-B", "verify_sst_wall.py", solver, "--np", "1", "--out", "."], work, env, "wall.log")
    logs = list(work.rglob("solver.log"))
    require(len(logs) == 5, "Missing an SST wall scenario")
    for path in logs:
        backend(path.read_text(), gpu, "Jacobi")
    print("PASS", work.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--amgx", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    require(not (args.cpu_only and args.amgx), "--amgx needs GPU tests")
    solver = args.solver.resolve(strict=True)
    root = args.out.resolve()
    root.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SU2_CUDA_AMGX", "SU2_CUDA_LU_SGS", "SU2_CUDA_RAS"))}
    env.update(OMP_NUM_THREADS="1", SU2_CUDA_GPUS="1")
    execute([sys.executable, "-B", CYL / "generate_mesh.py"], root, env, "mesh.log")
    points, cells, markers = read_mesh(root / "mesh.su2")
    _, topology = audit_mesh(points, cells, markers)
    methods = [("JACOBI", "Jacobi", {})]
    methods.append(("ILU", "ILU(0)", {}))
    methods.extend(("LU_SGS", f"LU-SGS({method})", {"SU2_CUDA_LU_SGS": method})
                   for method in ("MULTICOLOR", "LEVEL", "LINE", "JACOBI", "RAS"))
    if args.amgx:
        methods.append(("JACOBI", "AmgX AMG", {"SU2_CUDA_AMGX": "AMG"}))
    summary = {}
    for model in ("euler", "ns", "sa", "sst"):
        stem = "rans" if model in ("ns", "sa") else model
        base = dict(line.split("= ", 1) for line in (CYL / (stem + ".cfg")).read_text().splitlines()
                    if line and not line.startswith("%"))
        if model == "ns":
            base.update(SOLVER="NAVIER_STOKES", SCREEN_OUTPUT="( INNER_ITER, RMS_DENSITY, LIFT, DRAG )")
            for key in list(base):
                if "TURB" in key:
                    del base[key]
        base.update(ITER="3", OUTPUT_WRT_FREQ="3", OUTPUT_FILES="( RESTART )", OUTPUT_PRECISION="15",
                    CFL_NUMBER="0.05", LINEAR_SOLVER_ITER="12", LINEAR_SOLVER_ERROR="1e-10",
                    LINEAR_SOLVER_ILU_FILL_IN="0")
        cases = [] if args.cpu_only else (methods if model == "sst" else methods[:1])
        for index, (prec, label, options) in enumerate(methods[:1] + cases):
            gpu = index != 0
            key = model + ("-gpu-" + label.replace(" ", "-") if gpu else "-cpu")
            work = root / key
            work.mkdir()
            print("RUN", key, flush=True)
            shutil.copyfile(root / "mesh.su2", work / "mesh.su2")
            flag = "YES" if gpu else "NO"
            cfg = dict(base, ENABLE_CUDA=flag, CUDA_FLOW=flag, LINEAR_SOLVER_PREC=prec)
            # First two runs use AUTO. Replay the CPU's strict DCI for all
            # other preconditioners to test the file-based path too.
            if index > 1:
                shutil.copyfile(root / (model + "-cpu") / "assembled.dci", work / "input.dci")
                cfg["OVERSET_DCI_FILENAME"] = "input.dci"
            (work / "case.cfg").write_text("".join(f"{k}= {v}\n" for k, v in cfg.items()))
            log = execute([solver, "case.cfg"], work, dict(env, **options), "solver.log")
            backend(log, gpu, label)
            holes, rows = read_assembly(work / "assembled.dci", len(points))
            audit_assembly(points, cells, topology, holes, rows)
            if model == "sst":
                execute([sys.executable, "-B", CYL / "verify_sst.py"], work, env, "sst.log")
            names, data = restart(work / f"restart_{stem}.dat", len(points))
            check_constraints(names, data, holes, rows)
            monitor = history(work / f"history_{stem}.csv")
            if not gpu:
                reference, fields, assembly = data, names, (holes, rows)
                baseline = monitor
            require(assembly == (holes, rows) and names == fields, "DCI or field mismatch")
            require(monitor.keys() == baseline.keys(), "History field mismatch")
            errors = {field: max(abs(a[k] - b[k]) / max(1., abs(a[k])) for a, b in zip(reference, data))
                      for k, field in enumerate(names)}
            errors.update({field: max(abs(a - b) for a, b in zip(baseline[field], values))
                           for field, values in monitor.items()})
            summary[key] = errors
            (root / "errors.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(key, errors, flush=True)
            require(max(errors.values()) <= 1.e-8, f"CPU/GPU restart or history mismatch in {key}")
    wall(solver, root, False, env)
    if not args.cpu_only:
        wall(solver, root, True, env)
    print("PASS overset regression", root)


if __name__ == "__main__":
    main()
