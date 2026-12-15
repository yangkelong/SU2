#!/usr/bin/env python3
"""Compare SU2 CPU and resident CUDA MUSCL limiters on one or more devices."""

import argparse
from pathlib import Path
import tempfile

from cuda_extended_regression import check, options, periodic_box, rotational_case, solve, write_sector
from cuda_flux_regression import configuration, GG, LS, WLS

WANG = "VENKATAKRISHNAN_WANG"
EDGE = "VAN_ALBADA_EDGE"
LIMITERS = (WANG, EDGE, "BARTH_JESPERSEN", "NISHIKAWA_R3", "NISHIKAWA_R4", "NISHIKAWA_R5",
            "WALL_DISTANCE", "SHARP_EDGES", "VENKATAKRISHNAN", "NONE")


def cases():
    for limiter in LIMITERS:
        for model, flux, implicit, recon in (("wing", "ROE", True, LS), ("navier_stokes", "HLLC", False, GG),
                                              ("rans_sa", "ROE", False, WLS), ("rans_sst", "HLLC", True, WLS)):
            cfg = configuration(model, implicit=implicit, reconstruction=recon, limiter=limiter)
            cfg.update(CONV_NUM_METHOD_FLOW=flux, MUSCL_KAPPA_FLOW=0.25)
            if limiter in ("WALL_DISTANCE", "SHARP_EDGES"):
                cfg.update(ADJ_SHARP_LIMITER_COEFF=1.5, VENKAT_LIMITER_COEFF=0.1)
            if model.startswith("rans"):
                cfg.update(MUSCL_KAPPA_TURB=0.25)
            yield f"{model} {flux} {limiter}", cfg, 5233 if model == "wing" else None

    # In a mixed pair the other equation must not change the choice of limiter.
    for flow, turb in ((WANG, EDGE), (EDGE, WANG), ("WALL_DISTANCE", "SHARP_EDGES"),
                       ("NISHIKAWA_R4", "BARTH_JESPERSEN"), ("VENKATAKRISHNAN", "NISHIKAWA_R3"),
                       ("NONE", EDGE), (WANG, WANG)):
        cfg = configuration("rans_sst", gradient=WLS, reconstruction=GG, limiter=flow)
        cfg.update(SLOPE_LIMITER_TURB=turb, LIMITER_ITER=2)
        yield f"SST cutoff {flow} {turb}", cfg, None
    for limiter in (WANG, EDGE, "NISHIKAWA_R5"):
        cfg = options("rans_sst_unsteady")
        cfg.update(SLOPE_LIMITER_FLOW=limiter, SLOPE_LIMITER_TURB=limiter, LIMITER_ITER=1)
        yield f"SST BDF2 cutoff {limiter}", cfg, None
        cfg = configuration("rans_sst", muscl=False, gradient=WLS)
        cfg.update(CONV_NUM_METHOD_FLOW="JST", MUSCL_TURB="YES", SLOPE_LIMITER_TURB=limiter)
        yield f"JST with SST {limiter}", cfg, None
    with tempfile.TemporaryDirectory() as folder:
        mesh = Path(folder) / "sector.su2"
        points = write_sector(mesh, 3)
        for limiter in LIMITERS:
            cfg = rotational_case(mesh, 3, "rans_sst", "EULER_IMPLICIT")
            cfg.update(CONV_NUM_METHOD_FLOW="HLLC", MUSCL_FLOW="YES", MUSCL_TURB="YES",
                       SLOPE_LIMITER_FLOW=limiter, SLOPE_LIMITER_TURB=limiter, NUM_METHOD_GRAD_RECON=WLS)
            yield f"rotated SST {limiter}", cfg, points
        cfg = periodic_box()
        cfg.update(MUSCL_FLOW="YES", SLOPE_LIMITER_FLOW=WANG, NUM_METHOD_GRAD_RECON=GG)
        yield "periodic Euler Wang", cfg, None

    # On nearly uniform stencils the Barth limiter uses machine epsilon.
    for flux in ("HLLC", "ROE"):
        cfg = configuration("rans_sst", reconstruction=WLS, limiter="BARTH_JESPERSEN")
        cfg.update(ITER=12, CONV_NUM_METHOD_FLOW=flux, MUSCL_KAPPA_FLOW=0.25, MUSCL_KAPPA_TURB=0.25)
        yield f"SST Barth WLS {flux} 12 steps", cfg, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    if min(args.gpus) < 1:
        parser.error("GPU counts must be positive")
    solver = args.solver.resolve()
    for count, (name, cfg, points) in enumerate(cases(), 1):
        print(f"Checking {count} {name}", flush=True)
        ref = solve(solver, cfg, None, sector_points=points)
        if cfg["SLOPE_LIMITER_FLOW"] == "WALL_DISTANCE" and name.startswith(("wing ", "navier_stokes ")):
            # A missing wall-distance field would silently make every edge first order.
            first_order = dict(cfg, MUSCL_FLOW="NO")
            first_order.pop("NUM_METHOD_GRAD_RECON", None)
            base = solve(solver, first_order, None, sector_points=points)
            restart = next(key for key in ref if key != "history.csv")
            component = "Momentum_y" if points else "Momentum_z"
            if max(abs(a - b) for a, b in zip(ref[restart][component], base[restart][component])) < 1e-10:
                raise RuntimeError(f"{name} unexpectedly identical to first order")
        if cfg["SLOPE_LIMITER_FLOW"] == "SHARP_EDGES" and name.startswith("wing "):
            # The wing has a sharp trailing edge. A smooth box can miss a disabled modifier.
            smooth = solve(solver, dict(cfg, SLOPE_LIMITER_FLOW="VENKATAKRISHNAN"), None, sector_points=points)
            restart = next(key for key in ref if key != "history.csv")
            if max(abs(a - b) for a, b in zip(ref[restart]["Momentum_y"], smooth[restart]["Momentum_y"])) < 1e-10:
                raise RuntimeError(f"{name} ignored the sharp edge")
        for n in args.gpus:
            check(ref, solve(solver, cfg, n, sector_points=points))
    print(f"PASS  {count} limiter cases per GPU count {args.gpus}")


if __name__ == "__main__":
    main()
