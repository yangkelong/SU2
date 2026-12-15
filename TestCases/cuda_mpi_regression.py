#!/usr/bin/env python3
"""Regress MPI CUDA flow against the original single-process CUDA and CPU solvers.

Example:
  python3 TestCases/cuda_mpi_regression.py ./SU2_CFD_MPI --serial ./SU2_CFD \
      --gpus 2 --mpiexec mpiexec.mpich

Each MPI rank sets SU2_CUDA_GPUS=1 and inherits CUDA_VISIBLE_DEVICES. The
original CUDA solver uses SU2_CUDA_GPUS=N. Use --extended for periodic and
unsteady cases, --models to select models, and --list to list case names.
"""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from cuda_extended_regression import options, periodic_box, rotational_case, write_sector, supersonic_cases
from cuda_flux_regression import configuration


GPU_COUNTS = (1, 2, 4, 6)
MODELS = ("euler", "navier_stokes", "rans_sa", "rans_sst")
MODEL_ALIASES = {
    "euler": "euler",
    "ns": "navier_stokes",
    "navier_stokes": "navier_stokes",
    "sa": "rans_sa",
    "rans_sa": "rans_sa",
    "sst": "rans_sst",
    "rans_sst": "rans_sst",
}
TIMING_FIELDS = {"FlowIterTime(s)", "IterTime(s)"}
REQUIRED_RESTART_FIELDS = {"Density", "Momentum_x", "Momentum_y", "Momentum_z", "Energy", "CFL", "Delta_Time"}


def output_options(cfg):
    """Add deterministic, noncompact ASCII output to an existing test configuration."""
    result = dict(cfg)
    result.update(
        OUTPUT_PRECISION=15,
        OUTPUT_FILES="(RESTART_ASCII)",
        OUTPUT_WRT_FREQ=1,
        RESTART_FILENAME="restart_flow",
        WRT_RESTART_COMPACT="NO",
        VOLUME_OUTPUT="(COORDINATES,SOLUTION,PRIMITIVE,RESIDUAL,TIMESTEP)",
        HISTORY_OUTPUT="(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,LINSOL,CFL_NUMBER)",
        HISTORY_WRT_FREQ_INNER=1,
    )
    return result


def cases(directory):
    """Return (name, model, extended, configuration) tuples."""
    explicit = configuration("euler", implicit=False, muscl=False)
    yield "euler_explicit", "euler", False, output_options(explicit)

    implicit = configuration("euler", implicit=True, muscl=False)
    implicit.update(LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI",
                    LINEAR_SOLVER_ITER=8, LINEAR_SOLVER_ERROR="1E-12")
    yield "euler_implicit_jacobi", "euler", False, output_options(implicit)

    restarted = dict(implicit, LINEAR_SOLVER="RESTARTED_FGMRES",
                     LINEAR_SOLVER_RESTART_FREQUENCY=3, LINEAR_SOLVER_ITER=12)
    yield "euler_restarted_fgmres", "euler", False, output_options(restarted)

    ilu = dict(implicit, LINEAR_SOLVER="RESTARTED_FGMRES", LINEAR_SOLVER_RESTART_FREQUENCY=4,
               LINEAR_SOLVER_PREC="ILU", LINEAR_SOLVER_ILU_FILL_IN=0,
               LINEAR_SOLVER_ITER=24, LINEAR_SOLVER_ERROR="1E-12")
    yield "euler_implicit_ilu", "euler", False, output_options(ilu)

    for model in MODELS[1:]:
        cfg = configuration(model, implicit=True, muscl=False)
        cfg.update(LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI",
                   LINEAR_SOLVER_ITER=8, LINEAR_SOLVER_ERROR="1E-12")
        yield f"{model}_implicit", model, False, output_options(cfg)

    from cuda_multi_periodic_regression import translation
    muscl = configuration("rans_sst", gradient="WEIGHTED_LEAST_SQUARES")
    yield "sst_muscl_wls", "rans_sst", True, output_options(muscl)
    for model, scheme in (("euler", "JST_KE"), ("rans_sa", "MSW")):
        yield f"{model}_two_pairs_{scheme}", model, True, output_options(translation(model, scheme, True))
    adaptive = dict(restarted, CFL_ADAPT="YES", CFL_ADAPT_PARAM="(0.5,1.1,0.1,5,0.01,0)")
    yield "euler_cfl", "euler", True, output_options(adaptive)

    wing = configuration("wing", muscl=False)
    wing.update(ITER=4, LINEAR_SOLVER_ITER=12, LINEAR_SOLVER_ERROR="1E-11")
    yield "euler_naca", "euler", True, output_options(wing)
    periodic = periodic_box()
    periodic.update(TIME_DISCRE_FLOW="EULER_IMPLICIT", ITER=8,
                    LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI",
                    LINEAR_SOLVER_ITER=8, LINEAR_SOLVER_ERROR="1E-12")
    yield "euler_periodic_implicit", "euler", True, output_options(periodic)

    unsteady = options("rans_sst_unsteady")
    unsteady.update(TIME_ITER=3, INNER_ITER=4, OUTPUT_WRT_FREQ=1,
                    LINEAR_SOLVER_ITER=8, LINEAR_SOLVER_ERROR="1E-12")
    yield "rans_sst_unsteady_bdf2", "rans_sst", True, output_options(unsteady)
    yield "ns_channel", "navier_stokes", True, output_options(options("navier_stokes_channel"))
    yield "euler_supersonic", "euler", True, output_options(list(supersonic_cases())[1][1])
    mesh = Path(directory) / "sector.su2"
    write_sector(mesh, 3)
    yield "sst_rotation", "rans_sst", True, output_options(
        rotational_case(mesh, 3, "rans_sst", "EULER_IMPLICIT"))


def read_csv(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        try:
            fields = tuple(field.strip() for field in next(reader))
        except StopIteration as exc:
            raise RuntimeError(f"Empty CSV file: {path}") from exc
        if not fields or len(set(fields)) != len(fields):
            raise RuntimeError(f"Invalid CSV header: {path}")
        rows = []
        for line, row in enumerate(reader, 2):
            if not row:
                continue
            if len(row) != len(fields):
                raise RuntimeError(f"Wrong column count in {path}, line {line}")
            try:
                rows.append(dict(zip(fields, map(float, row))))
            except ValueError as exc:
                raise RuntimeError(f"Non-numeric value in {path}, line {line}") from exc
    if not rows:
        raise RuntimeError(f"No data rows in {path}")
    return fields, rows


def run_solver(solver, cfg, backend, gpus, mpiexec, timeout, amgx=None, amgx_turb=None):
    """Run one backend in an isolated directory and return its log, history and restarts."""
    cuda = backend != "cpu"
    settings = dict(cfg, ENABLE_CUDA="YES" if cuda else "NO", CUDA_FLOW="YES" if cuda else "NO")
    env = os.environ.copy()
    env.pop("SU2_CUDA_AMGX", None)
    env.pop("SU2_CUDA_AMGX_TURB", None)
    if amgx:
        env["SU2_CUDA_AMGX"] = amgx
    if amgx_turb:
        env["SU2_CUDA_AMGX_TURB"] = amgx_turb
    if cuda:
        env["SU2_CUDA_GPUS"] = str(gpus if backend == "serial" else 1)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("SU2_CUDA_GPUS", None)

    with tempfile.TemporaryDirectory(prefix="cuda_mpi_regression_") as directory:
        work = Path(directory)
        (work / "run.cfg").write_text("".join(f"{key}= {value}\n" for key, value in settings.items()))
        if backend == "mpi":
            command = [mpiexec, "-n", str(gpus), str(solver), "-t", "1", "run.cfg"]
        else:
            command = [str(solver), "-t", "1", "run.cfg"]
        try:
            completed = subprocess.run(command, cwd=work, env=env, text=True, timeout=timeout,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{backend} timed out after {timeout} s\n{exc.stdout or ''}") from exc
        log = completed.stdout
        if completed.returncode:
            raise RuntimeError(f"{backend} failed with exit code {completed.returncode}\n{log}")
        if backend == "mpi" and gpus > 1:
            requested = env.get("SU2_CUDA_COMM")
            if requested and log.count("transport " + requested) < gpus:
                raise RuntimeError(f"Missing MPI transport {requested} on one or more ranks\n{log}")
            if amgx:
                expected = env.get("SU2_CUDA_AMGX_COMM", "MPI_DIRECT" if requested == "MPI_DIRECT" else "MPI")
                if f"CUDA AmgX communicator {expected}" not in log:
                    raise RuntimeError(f"Missing AmgX communicator {expected}\n{log}")
        if ("CUDA resident" in log) != cuda:
            raise RuntimeError(f"{backend} used an unexpected solver backend\n{log}")
        if amgx and "CUDA AmgX flow FGMRES/" + ("block Jacobi" if amgx == "JACOBI" else "AMG") not in log:
            raise RuntimeError(f"AmgX was requested but did not run\n{log}")
        if backend == "serial" and gpus > 1 and f"CUDA partitions: {gpus}" not in log:
            raise RuntimeError(f"Original solver did not use {gpus} GPUs\n{log}")
        if backend == "mpi":
            partitions = [int(value) for value in re.findall(r"CUDA MPI partitions:\s*(\d+)", log)]
            if gpus > 1 and partitions != [gpus]:
                raise RuntimeError(f"MPI log does not confirm CUDA MPI partitions: {gpus}\n{log}")

        history = read_csv(work / "history.csv")
        restart_paths = sorted(work.glob("restart_flow*.csv"))
        if not restart_paths:
            raise RuntimeError(f"{backend} wrote no ASCII restart files\n{log}")
        restarts = {path.name: read_csv(path) for path in restart_paths}
    return {"history": history, "restarts": restarts, "log": log}


def expected_iterations(cfg):
    time_steps = int(cfg.get("TIME_ITER", 1))
    inner = int(cfg.get("INNER_ITER", cfg.get("ITER", 1)))
    return [(time, iteration) for time in range(time_steps) for iteration in range(inner)]


def validate_result(cfg, result, label):
    fields, rows = result["history"]
    for row in rows:
        for field, value in row.items():
            if not math.isfinite(value):
                raise RuntimeError(f"{label}: non-finite history {field}")
    iterations = [(int(row["Time_Iter"]), int(row["Inner_Iter"])) for row in rows]
    if iterations != expected_iterations(cfg):
        raise RuntimeError(f"{label}: missing, duplicated, or reordered history iterations")
    for required in ("rms[Rho]", "CL", "CD"):
        if required not in fields:
            raise RuntimeError(f"{label}: history is missing {required}")
    if not any("CFL" in field for field in fields):
        raise RuntimeError(f"{label}: history is missing CFL output")
    for field in TIMING_FIELDS.intersection(fields):
        if any(row[field] <= 0 for row in rows):
            raise RuntimeError(f"{label}: invalid {field}")

    if cfg.get("LINEAR_SOLVER_PREC") == "ILU":
        tolerance = float(cfg["LINEAR_SOLVER_ERROR"])
        for row in rows:
            for field, value in row.items():
                if field.startswith("LinSolRes") and 10 ** value > tolerance * 1.000001:
                    raise RuntimeError(f"{label}: {field} did not reach the requested linear tolerance")

    for name, (restart_fields, restart_rows) in result["restarts"].items():
        missing = REQUIRED_RESTART_FIELDS.difference(restart_fields)
        if "z" not in restart_fields and "rms[RhoW]" not in fields:
            missing.discard("Momentum_z")
        if missing:
            raise RuntimeError(f"{label}: {name} is missing {sorted(missing)}")
        for row in restart_rows:
            for field, value in row.items():
                if not math.isfinite(value):
                    raise RuntimeError(f"{label}: non-finite {field} in {name}")
            for field in ("CFL", "Delta_Time", "Turb_CFL", "Turb_Delta_Time"):
                if field in row and row[field] <= 0:
                    raise RuntimeError(f"{label}: nonpositive {field} in {name}")


def is_log_residual(field):
    return field.startswith("rms[") or field.startswith("LinSolRes")


def compare_values(a, b, field, rtol, atol, location):
    if is_log_residual(field):
        a, b = 10 ** a, 10 ** b
    if not (math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=rtol, abs_tol=atol)):
        raise RuntimeError(f"{location}: {field} mismatch, reference {a}, actual {b}")


def compare_history(reference, actual, label, rtol, atol, ilu=False):
    ref_fields, ref_rows = reference
    actual_fields, actual_rows = actual
    if ref_fields != actual_fields or len(ref_rows) != len(actual_rows):
        raise RuntimeError(f"{label}: history columns or row counts differ")
    for index, (ref, row) in enumerate(zip(ref_rows, actual_rows)):
        for field in ref_fields:
            if field in TIMING_FIELDS:
                continue
            if ilu and (field.startswith("LinSol") or field.startswith("Linear_Solver")):
                continue
            compare_values(ref[field], row[field], field, rtol, atol, f"{label}, history row {index}")


def coordinate_index(fields, rows, label):
    coordinates = tuple(name for name in ("x", "y", "z") if name in fields)
    if len(coordinates) < 2:
        raise RuntimeError(f"{label}: restart has no complete coordinate output")
    indexed = {}
    for row in rows:
        key = tuple(round(row[name], 12) for name in coordinates)
        if key in indexed:
            raise RuntimeError(f"{label}: duplicate restart coordinates {key}")
        indexed[key] = row
    return coordinates, indexed


def compare_restart(reference, actual, label, rtol, atol):
    ref_fields, ref_rows = reference
    actual_fields, actual_rows = actual
    if ref_fields != actual_fields or len(ref_rows) != len(actual_rows):
        raise RuntimeError(f"{label}: restart columns or point counts differ")
    coordinates, ref_points = coordinate_index(ref_fields, ref_rows, label + " reference")
    _, actual_points = coordinate_index(actual_fields, actual_rows, label + " actual")
    if ref_points.keys() != actual_points.keys():
        raise RuntimeError(f"{label}: restart coordinates differ")
    ignored = set(coordinates) | {"PointID"}
    for key, ref in ref_points.items():
        row = actual_points[key]
        for coordinate in coordinates:
            compare_values(ref[coordinate], row[coordinate], coordinate, rtol, atol, f"{label}, point {key}")
        for field in ref_fields:
            if field not in ignored:
                compare_values(ref[field], row[field], field, rtol, atol, f"{label}, point {key}")


def compare_results(reference, actual, label, rtol, atol, ilu=False):
    compare_history(reference["history"], actual["history"], label, rtol, atol, ilu)
    ref_restarts = reference["restarts"]
    actual_restarts = actual["restarts"]
    if ref_restarts.keys() != actual_restarts.keys():
        raise RuntimeError(f"{label}: restart file names differ")
    for name in ref_restarts:
        compare_restart(ref_restarts[name], actual_restarts[name], f"{label}, {name}", rtol, atol)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solver", nargs="?", type=Path, help="MPI-enabled CUDA SU2_CFD")
    parser.add_argument("--serial", type=Path, help="original single-process CUDA/CPU SU2_CFD")
    parser.add_argument("--gpus", type=int, nargs="+", choices=GPU_COUNTS, default=[2], metavar="N",
                        help="GPU/MPI-rank counts: 1, 2, 4, or 6 (default: 2)")
    parser.add_argument("--mpiexec", default="mpiexec.mpich", help="MPI launcher (default: mpiexec.mpich)")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_ALIASES), metavar="MODEL",
                        help="euler, ns/navier_stokes, sa/rans_sa, sst/rans_sst")
    parser.add_argument("--cases", nargs="+", help="only run these named cases, including extended cases")
    parser.add_argument("--extended", action="store_true", help="add periodic and unsteady cases")
    parser.add_argument("--list", action="store_true", help="list selected case names without running solvers")
    parser.add_argument("--timeout", type=float, default=300, help="timeout per solver invocation in seconds")
    parser.add_argument("--rtol", type=float, default=1e-8, help="relative numerical comparison tolerance")
    parser.add_argument("--atol", type=float, default=1e-12, help="absolute numerical comparison tolerance")
    args = parser.parse_args()
    if not args.list and (args.solver is None or args.serial is None):
        parser.error("solver and --serial are required unless --list is used")
    if args.timeout <= 0 or args.rtol < 0 or args.atol < 0 or not all(
            math.isfinite(value) for value in (args.timeout, args.rtol, args.atol)):
        parser.error("timeout must be positive and tolerances must be finite and nonnegative")
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus values must be distinct")
    args.models = {MODEL_ALIASES[name] for name in args.models} if args.models else set(MODELS)
    return parser, args


def main():
    with tempfile.TemporaryDirectory() as directory:
        check_cases(directory)


def check_cases(directory):
    parser, args = parse_args()
    available = [case for case in cases(directory) if case[1] in args.models]
    if args.cases:
        if set(args.cases) - {case[0] for case in available}:
            parser.error("unknown or filtered case name")
        available = [case for case in available if case[0] in args.cases]
        args.extended = True
    if args.list:
        for name, model, extended, _ in available:
            print(f"{name:32s} {model:16s} {'extended' if extended else 'default'}")
        return
    selected = [case for case in available if args.extended or not case[2]]
    if not selected:
        parser.error("no cases selected")
    solver = args.solver.resolve()
    serial = args.serial.resolve()
    for name, _, _, cfg in selected:
        ilu = cfg.get("LINEAR_SOLVER_PREC") == "ILU"
        print(f"Checking {name}: CPU reference", flush=True)
        cpu = run_solver(serial, cfg, "cpu", 1, args.mpiexec, args.timeout)
        validate_result(cfg, cpu, f"{name} CPU")
        for gpus in args.gpus:
            print(f"Checking {name}: original {gpus}-GPU and MPI rank {gpus} runs", flush=True)
            original = run_solver(serial, cfg, "serial", gpus, args.mpiexec, args.timeout)
            mpi = run_solver(solver, cfg, "mpi", gpus, args.mpiexec, args.timeout)
            validate_result(cfg, original, f"{name} original GPU {gpus}")
            validate_result(cfg, mpi, f"{name} MPI GPU {gpus}")
            compare_results(cpu, original, f"{name}, CPU versus original GPU {gpus}", args.rtol, args.atol, ilu)
            compare_results(cpu, mpi, f"{name}, CPU versus MPI GPU {gpus}", args.rtol, args.atol, ilu)
            compare_results(original, mpi, f"{name}, original versus MPI GPU {gpus}", args.rtol, args.atol, ilu)
            print(f"PASS  {name}, {gpus} GPU(s)", flush=True)
    print(f"PASS  {len(selected)} case(s), GPU counts {args.gpus}, extended={args.extended}")


if __name__ == "__main__":
    main()
