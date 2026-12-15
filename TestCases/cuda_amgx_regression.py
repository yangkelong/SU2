#!/usr/bin/env python3
"""Compare AmgX flow/turbulence solves to CPU SU2 and verify true residuals."""

import argparse
from pathlib import Path

from cuda_mpi_regression import (GPU_COUNTS, compare_results, configuration, output_options, periodic_box,
                                 run_solver, validate_result)


RANS_MODELS = {"sa": "SA", "sst": "SST"}


def cases():
    yield "euler", configuration("euler", muscl=False)
    yield "wing", configuration("wing", muscl=False)
    yield "ns", configuration("navier_stokes")
    yield "sa", configuration("rans_sa", muscl=False)
    yield "sst", configuration("rans_sst")
    yield "periodic", dict(periodic_box(), TIME_DISCRE_FLOW="EULER_IMPLICIT")


def check_backend(result, name, prec, native_turbulence):
    preconditioner = "block Jacobi" if prec == "JACOBI" else "AMG"
    expected = "CUDA AmgX flow FGMRES/" + preconditioner
    if name in RANS_MODELS:
        model = RANS_MODELS[name]
        if native_turbulence:
            expected += f", native {model} turbulence solver"
        else:
            expected += f", AmgX {model} turbulence FGMRES/{preconditioner}"
    if expected not in result["log"]:
        raise RuntimeError(f"Expected backend {expected!r}, but it did not run\n{result['log']}")


def check_residual(result, field, tolerance, label):
    if field not in result["history"][0]:
        raise RuntimeError(f"{label}: history is missing {field}")
    maximum = max(10 ** row[field] for row in result["history"][1])
    if maximum > 1.01 * tolerance:
        raise RuntimeError(f"{label} {field} relative residual {maximum} exceeds tolerance")
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec.mpich")
    parser.add_argument("--gpus", type=int, choices=GPU_COUNTS, nargs="+", default=[1, 2])
    parser.add_argument("--prec", choices=["JACOBI", "AMG"], nargs="+", default=["JACOBI", "AMG"])
    parser.add_argument("--cases", nargs="+", choices=[name for name, _ in cases()])
    parser.add_argument("--native-turbulence", action="store_true",
                        help="Use native SA/SST transport as a control while flow stays on AmgX")
    parser.add_argument("--rans-tolerance", type=float, default=1e-11,
                        help="Set below 1e-12 to exercise residual refinement for SA/SST")
    args = parser.parse_args()
    if not 0 < args.rans_tolerance < 1:
        parser.error("--rans-tolerance must be between zero and one")
    solver = args.solver.resolve()
    for name, case in cases():
        if args.cases and name not in args.cases:
            continue
        cfg = output_options(case)
        cfg.update(ITER=4, LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI",
                   LINEAR_SOLVER_ERROR="1E-11", LINEAR_SOLVER_ITER=30)
        if name in RANS_MODELS:
            cfg.update(LINEAR_SOLVER_ERROR=str(args.rans_tolerance))
        if name == "wing":
            # Small surface pressure differences amplify the final Krylov error.
            cfg.update(LINEAR_SOLVER_ERROR="1E-12", LINEAR_SOLVER_ITER=50)
        ref = run_solver(solver, cfg, "cpu", 1, args.mpiexec, 90)
        validate_result(cfg, ref, name + " CPU")
        for prec in args.prec:
            for n in args.gpus:
                native = args.native_turbulence and name in RANS_MODELS
                turbulence = ", native turbulence" if native else ""
                label = f"{name}, AmgX {prec}{turbulence}, {n} rank(s)"
                print("Checking " + label, flush=True)
                result = run_solver(solver, cfg, "mpi", n, args.mpiexec, 90, amgx=prec,
                                    amgx_turb="NATIVE" if native else None)
                validate_result(cfg, result, label)
                check_backend(result, name, prec, native)
                tolerance = float(cfg["LINEAR_SOLVER_ERROR"])
                maxima = {"LinSolRes": check_residual(result, "LinSolRes", tolerance, label)}
                if name in RANS_MODELS:
                    maxima["LinSolResTurb"] = check_residual(result, "LinSolResTurb", tolerance, label)
                # Krylov iteration counts and residual estimates differ between solvers.
                compare_results(ref, result, label, 1e-8, 1e-12, ilu=True)
                residuals = ", ".join(f"{field} {value:.4e}" for field, value in maxima.items())
                print(f"PASS  {label}, {residuals}", flush=True)


if __name__ == "__main__":
    main()
