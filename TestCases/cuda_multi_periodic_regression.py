#!/usr/bin/env python3
"""Check intersecting periodic pairs and physical time histories against CPU SU2."""

import argparse
from pathlib import Path
import tempfile

from cuda_extended_regression import check, periodic_box, rotational_case, solve, write_sector
from cuda_flux_regression import configuration, WLS, VENKAT

MODELS = ("euler", "navier_stokes", "rans_sa", "rans_sst")
MARCH = {"BDF1": "DUAL_TIME_STEPPING-1ST_ORDER", "BDF2": "DUAL_TIME_STEPPING-2ND_ORDER",
         "DIRECT": "TIME_STEPPING"}


def unsteady(cfg, marching):
    cfg = dict(cfg)
    del cfg["ITER"]
    cfg.update(TIME_DOMAIN="YES", TIME_MARCHING=MARCH[marching], TIME_ITER=3, TIME_STEP="1e-5",
               UNST_CFL_NUMBER=0, MAX_TIME=1, OUTPUT_WRT_FREQ=1, HISTORY_WRT_FREQ_INNER=1)
    if marching != "DIRECT":
        cfg["INNER_ITER"] = 3
    return cfg


def translation(model, scheme, implicit):
    cfg = configuration(model, implicit, muscl=scheme not in ("JST", "JST_KE"))
    cfg.pop("MARKER_SYM", None)
    first = periodic_box()["MARKER_PERIODIC"][:-1]
    cfg.update(CONV_NUM_METHOD_FLOW=scheme, ITER=5, SIDESLIP_ANGLE=2, MARKER_FAR="(z_plus)",
               MARKER_PERIODIC=first + ",x_minus,x_plus,0,0,0,0,0,0,1,0,0)")
    return cfg


def cases():
    with tempfile.TemporaryDirectory() as directory:
        mesh = Path(directory) / "sector.su2"
        points = write_sector(mesh, 3, split_caps=True)
        for model in MODELS:
            for implicit in (False, True):
                mode = "EULER_IMPLICIT" if implicit else "EULER_EXPLICIT"
                for scheme in ("ROE", "JST", "JST_KE", "MSW"):
                    cfg = translation(model, scheme, implicit)
                    yield f"{model} {mode} {scheme} two translations", cfg, None
                    yield f"{model} {mode} {scheme} BDF2", unsteady(cfg, "BDF2"), None
                cfg = rotational_case(mesh, 3, model, mode)
                cfg.update(MARKER_FAR="(outer)", ITER=5,
                           MARKER_PERIODIC=cfg["MARKER_PERIODIC"][:-1] + ",caps,upper,0,0,0,0,0,0,0,0,0.4)")
                yield f"{model} {mode} rotation + translation", cfg, points
                yield f"{model} {mode} mixed BDF1", unsteady(cfg, "BDF1"), points
                cfg.update(CONV_NUM_METHOD_FLOW="MSW", MUSCL_FLOW="YES", SLOPE_LIMITER_FLOW=VENKAT,
                           NUM_METHOD_GRAD=WLS, NUM_METHOD_GRAD_RECON=WLS)
                if model.startswith("rans"):
                    cfg.update(MUSCL_TURB="YES", SLOPE_LIMITER_TURB=VENKAT)
                yield f"{model} {mode} mixed BDF2 MSW MUSCL", unsteady(cfg, "BDF2"), points
                if not model.startswith("rans"):
                    yield f"{model} {mode} direct", unsteady(translation(model, "ROE", implicit), "DIRECT"), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    if min(args.gpus) < 1:
        parser.error("GPU counts must be positive")
    solver = args.solver.resolve()
    for number, (name, cfg, points) in enumerate(cases(), 1):
        print(f"Checking {number} {name}", flush=True)
        reference = solve(solver, cfg, None, sector_points=points)
        for devices in args.gpus:
            check(reference, solve(solver, cfg, devices, sector_points=points))
    print(f"PASS  {number} periodic cases per GPU count {args.gpus}")


if __name__ == "__main__":
    main()
