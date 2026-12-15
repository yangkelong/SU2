#!/usr/bin/env python3
"""Compare AmgX flow solves to CPU SU2 and verify the true residual on every step."""

import argparse
from pathlib import Path

from cuda_mpi_regression import (GPU_COUNTS, compare_results, configuration, output_options, periodic_box,
                                 run_solver, validate_result)


def cases():
    yield "euler", configuration("euler", muscl=False)
    yield "wing", configuration("wing", muscl=False)
    yield "ns", configuration("navier_stokes")
    yield "sa", configuration("rans_sa", muscl=False)
    yield "sst", configuration("rans_sst")
    yield "periodic", dict(periodic_box(), TIME_DISCRE_FLOW="EULER_IMPLICIT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec.mpich")
    parser.add_argument("--gpus", type=int, choices=GPU_COUNTS, nargs="+", default=[1, 2])
    parser.add_argument("--prec", choices=["JACOBI", "AMG"], nargs="+", default=["JACOBI", "AMG"])
    parser.add_argument("--cases", nargs="+", choices=[name for name, _ in cases()])
    args = parser.parse_args()
    solver = args.solver.resolve()
    for name, case in cases():
        if args.cases and name not in args.cases:
            continue
        cfg = output_options(case)
        cfg.update(ITER=4, LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI",
                   LINEAR_SOLVER_ERROR="1E-11", LINEAR_SOLVER_ITER=30)
        if name == "wing":
            # Small surface pressure differences amplify the final Krylov error.
            cfg.update(LINEAR_SOLVER_ERROR="1E-12", LINEAR_SOLVER_ITER=50)
        ref = run_solver(solver, cfg, "cpu", 1, args.mpiexec, 90)
        validate_result(cfg, ref, name + " CPU")
        for prec in args.prec:
            for n in args.gpus:
                label = f"{name}, AmgX {prec}, {n} rank(s)"
                print("Checking " + label, flush=True)
                result = run_solver(solver, cfg, "mpi", n, args.mpiexec, 90, amgx=prec)
                validate_result(cfg, result, label)
                maximum = max(10 ** row["LinSolRes"] for row in result["history"][1])
                if maximum > 1.01 * float(cfg["LINEAR_SOLVER_ERROR"]):
                    raise RuntimeError(f"{label} true relative residual {maximum} exceeds tolerance")
                # Krylov iteration counts and residual estimates differ between solvers.
                compare_results(ref, result, label, 1e-8, 1e-12, ilu=True)
                print(f"PASS  {label}, max true residual {maximum:.4e}", flush=True)


if __name__ == "__main__":
    main()
