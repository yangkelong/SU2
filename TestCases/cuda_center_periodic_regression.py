#!/usr/bin/env python3
"""Compare JST, JST_KE and MSW on one steady periodic pair on CPU and GPUs."""

import argparse
from pathlib import Path
import tempfile

from cuda_extended_regression import check, periodic_box, rotational_case, solve, viscous_periodic, write_sector

SCHEMES = ("JST", "JST_KE", "MSW")
MODELS = ("euler", "navier_stokes", "rans_sa", "rans_sst")
MODES = ("EULER_EXPLICIT", "EULER_IMPLICIT")


def configuration(model, mode, scheme):
    cfg = periodic_box() if model == "euler" else viscous_periodic(model, mode)
    cfg.update(CONV_NUM_METHOD_FLOW=scheme, TIME_DISCRE_FLOW=mode, ITER=8, MUSCL_FLOW="NO")
    if model.startswith("rans"):
        cfg.update(TIME_DISCRE_TURB=mode, MUSCL_TURB="NO")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    solver = args.solver.resolve()
    count = 0

    for scheme in SCHEMES:
        for model in MODELS:
            for mode in MODES:
                count += 1
                print(f"Checking {count} {scheme} {model} {mode} translation", flush=True)
                cfg = configuration(model, mode, scheme)
                check(solve(solver, cfg, None), solve(solver, cfg, args.gpus))

    with tempfile.TemporaryDirectory() as folder:
        for dim in (2, 3):
            mesh = Path(folder) / f"sector_{dim}d.su2"
            points = write_sector(mesh, dim)
            for scheme in SCHEMES:
                for model in MODELS:
                    for mode in MODES:
                        count += 1
                        print(f"Checking {count} {scheme} {dim}D {model} {mode} rotation", flush=True)
                        cfg = rotational_case(mesh, dim, model, mode)
                        cfg.update(CONV_NUM_METHOD_FLOW=scheme, ITER=8)
                        check(solve(solver, cfg, None, sector_points=points),
                              solve(solver, cfg, args.gpus, sector_points=points))

    print(f"PASS  {count} centered/MSW periodic cases with {args.gpus} GPU(s)")


if __name__ == "__main__":
    main()
