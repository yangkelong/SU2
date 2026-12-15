#!/usr/bin/env python3
"""Validate resident CFL control, restarted Krylov and local block ILU(0) against SU2 CPU."""

import argparse
import math
from pathlib import Path
import tempfile

from cuda_extended_regression import check, options, rotational_case, solve, write_sector
from cuda_flux_regression import configuration


ADAPT = dict(CFL_NUMBER=0.1, CFL_ADAPT="YES", CFL_ADAPT_PARAM="(0.5,1.3,0.03,0.43,0.1,1)")
ILU = dict(LINEAR_SOLVER="RESTARTED_FGMRES", LINEAR_SOLVER_RESTART_FREQUENCY=3, LINEAR_SOLVER_ITER=24,
           LINEAR_SOLVER_PREC="ILU", LINEAR_SOLVER_ILU_FILL_IN=0, LINEAR_SOLVER_ERROR="1E-12")


def cases():
    for model in ("euler", "navier_stokes", "rans_sa", "rans_sst"):
        base = configuration(model)
        base.update(ITER=6, CFL_NUMBER=0.4, LINEAR_SOLVER_ERROR="1E-12")
        yield f"{model} restart", dict(base, LINEAR_SOLVER="RESTARTED_FGMRES",
                                      LINEAR_SOLVER_RESTART_FREQUENCY=3, LINEAR_SOLVER_ITER=11), None
        yield f"{model} early exit", dict(base, LINEAR_SOLVER="RESTARTED_FGMRES",
                                         LINEAR_SOLVER_RESTART_FREQUENCY=5, LINEAR_SOLVER_ITER=40), None
        yield f"{model} ILU", dict(base, **ILU), None
        cfg = dict(base, **ADAPT, WRT_RESTART_COMPACT="NO")
        cfg["VOLUME_OUTPUT"] = ("(COORDINATES,SOLUTION,CFL,TURB_CFL)" if model.startswith("rans")
                                else "(COORDINATES,SOLUTION,CFL)")
        yield f"{model} adaptive", cfg, None
        yield f"{model} local relaxation", dict(cfg, MAX_UPDATE_FLOW=0.0003), None
        yield f"{model} ILU adaptive", dict(cfg, **ILU), None
        yield f"{model} decrease", dict(cfg, LINEAR_SOLVER_ITER=1,
                                        CFL_ADAPT_PARAM="(0.5,1.3,0.03,0.43,1E-4,1)"), None
        yield f"{model} explicit", dict(configuration(model, implicit=False), **ADAPT), None

    for frequency in (0, 1, 7):
        cfg = configuration("euler", muscl=False)
        cfg.update(CFL_NUMBER=15, ITER=2, LINEAR_SOLVER_ITER=37, LINEAR_SOLVER_ERROR="1e-13")
        if frequency:
            cfg.update(LINEAR_SOLVER="RESTARTED_FGMRES", LINEAR_SOLVER_RESTART_FREQUENCY=frequency)
        yield f"long solve {frequency}", cfg, None

    for mode in ("EULER_IMPLICIT", "EULER_EXPLICIT"):
        cfg = options("rans_sst_unsteady")
        cfg.update(**ADAPT, TIME_DISCRE_FLOW=mode, TIME_DISCRE_TURB=mode)
        if mode == "EULER_IMPLICIT":
            cfg.update(**ILU)
        yield f"SST BDF2 adaptive {mode}", cfg, None

    with tempfile.TemporaryDirectory() as folder:
        mesh = Path(folder) / "sector.su2"
        points = write_sector(mesh, 3)
        for model in ("euler", "rans_sst"):
            cfg = rotational_case(mesh, 3, model, "EULER_IMPLICIT")
            cfg.update(**ADAPT, **ILU)
            yield f"{model} ILU rotation", cfg, points


def validate(name, cfg, result):
    history = result["history.csv"]
    if cfg["CFL_ADAPT"] == "YES":
        lo, hi = history["Min CFL"], history["Max CFL"]
        if not all(0.03 - 1e-12 <= a <= b <= 0.43 + 1e-12 for a, b in zip(lo, hi)):
            raise RuntimeError(f"Invalid adaptive range for {name}")
        if name.endswith("local relaxation") and not any(a < b for a, b in zip(lo, hi)):
            raise RuntimeError(f"Expected nonuniform CFL for {name}")
        if name.endswith("decrease") and min(lo) >= float(cfg["CFL_NUMBER"]):
            raise RuntimeError(f"CFL did not decrease for {name}")
    if cfg["TIME_DISCRE_FLOW"] != "EULER_IMPLICIT":
        return
    iterations = history["Linear_Solver_Iterations"]
    if name.startswith("long solve") and max(iterations) <= 32:
        raise RuntimeError(f"Did not cross the old 32 step limit for {name}")
    if name.endswith("early exit") and not all(5 < n < 40 for n in iterations):
        raise RuntimeError(f"Did not converge early after restart for {name}")
    if any(not math.isfinite(v) or n < 0 or n > int(cfg["LINEAR_SOLVER_ITER"])
           for n, v in zip(iterations, history["LinSolRes"])):
        raise RuntimeError(f"Invalid Krylov history for {name}")
    if cfg["LINEAR_SOLVER_PREC"] == "ILU":
        if any(10**v > float(cfg["LINEAR_SOLVER_ERROR"]) for v in history["LinSolRes"]):
            raise RuntimeError(f"ILU failed to reach the linear tolerance for {name}")
        # Coloring and partitioning change ILU's convergence trajectory.
        # Compare converged flow fields, RMS, loads and all CFL values.
        for key in list(history):
            if "LinSol" in key or "Linear_Solver" in key:
                del history[key]
    else:
        for key in history:
            if "LinSolRes" in key:
                history[key] = tuple(10**value for value in history[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    solver = args.solver.resolve()
    if min(args.gpus) < 1:
        parser.error("GPU counts must be positive")
    for i, (name, cfg, pts) in enumerate(cases(), 1):
        print(f"Checking {i} {name}", flush=True)
        ref = solve(solver, cfg, None, sector_points=pts, linear=cfg["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT")
        validate(name, cfg, ref)
        for n in args.gpus:
            gpu = solve(solver, cfg, n, sector_points=pts, linear=cfg["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT")
            validate(name, cfg, gpu)
            check(ref, gpu)
    for settings, message in (
        (dict(LINEAR_SOLVER="RESTARTED_FGMRES", LINEAR_SOLVER_RESTART_FREQUENCY=0), "Krylov subspace"),
        (dict(LINEAR_SOLVER_ITER=1001), "Krylov subspace"),
        (dict(LINEAR_SOLVER_PREC="ILU", LINEAR_SOLVER_ILU_FILL_IN=1), "LINEAR_SOLVER_ILU_FILL_IN=0"),
    ):
        solve(solver, dict(configuration("euler"), **settings), args.gpus[0], reject=message)
    print(f"PASS  {i} implicit and adaptive cases per GPU count {args.gpus}, 3 option checks")


if __name__ == "__main__":
    main()
