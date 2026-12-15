#!/usr/bin/env python3
"""Check compressible CUDA fluxes, gradients and MUSCL against double-precision CPU SU2."""

import argparse
from pathlib import Path
import tempfile

from cuda_extended_regression import (check, options, periodic_box, rotational_case, solve, supersonic_cases,
                                      write_sector)
from cuda_flow_regression import QUICKSTART

GG, LS, WLS = "GREEN_GAUSS", "LEAST_SQUARES", "WEIGHTED_LEAST_SQUARES"
VENKAT = "VENKATAKRISHNAN"
UPWIND = ("AUSM", "AUSMPLUSUP", "HLLC", "SW", "MSW")
CENTERED = ("JST", "JST_KE")
MODELS = ("euler", "wing", "navier_stokes", "rans_sa", "rans_sst")


def configuration(model, implicit=True, muscl=True, gradient=GG, reconstruction=WLS, limiter=VENKAT):
    cfg = options("inv_NACA0012" if model == "wing" else model + "_box")
    if model == "wing":
        cfg.update(MESH_FORMAT="SU2", MESH_FILENAME=str(QUICKSTART / "mesh_NACA0012_inv.su2"))
    else:
        cfg["MESH_BOX_SIZE"] = "(13,9,7)"
    mode = "EULER_IMPLICIT" if implicit else "EULER_EXPLICIT"
    cfg.update(ITER=8, OUTPUT_PRECISION=15, OUTPUT_FILES="(RESTART_ASCII)", CFL_NUMBER=0.18,
               MUSCL_FLOW="YES" if muscl else "NO", NUM_METHOD_GRAD=gradient, TIME_DISCRE_FLOW=mode,
               LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI", LINEAR_SOLVER_ITER=6,
               SLOPE_LIMITER_FLOW=limiter, LINEAR_SOLVER_ERROR="1E-8")
    if muscl:
        cfg["NUM_METHOD_GRAD_RECON"] = reconstruction
    if model.startswith("rans"):
        cfg.update(MUSCL_TURB=cfg["MUSCL_FLOW"], SLOPE_LIMITER_TURB=limiter, TIME_DISCRE_TURB=mode)
    return cfg


def cases():
    for model in MODELS:
        points = 5233 if model == "wing" else None
        for g, r in ((GG, LS), (WLS, WLS), (WLS, GG), (GG, WLS)):
            yield f"{model} {g} {r}", configuration(model, gradient=g, reconstruction=r), points
        for scheme in UPWIND + CENTERED:
            for implicit, muscl in ((False, False), (True, False), (True, True)):
                if scheme in CENTERED and muscl:
                    continue
                cfg = configuration(model, implicit, muscl)
                cfg["CONV_NUM_METHOD_FLOW"] = scheme
                yield f"{scheme} {model} implicit={implicit} MUSCL={muscl}", cfg, points

    for scheme in UPWIND + CENTERED:
        for name, cfg in (list(supersonic_cases())[1], ("NS channel", options("navier_stokes_channel"))):
            yield f"{scheme} {name}", dict(cfg, CONV_NUM_METHOD_FLOW=scheme), None
        if scheme in UPWIND:
            cfg = configuration("wing", reconstruction=LS, limiter="VAN_ALBADA_EDGE")
            yield f"{scheme} LS Van Albada", dict(cfg, CONV_NUM_METHOD_FLOW=scheme), 5233
        if scheme in CENTERED:
            cfg = configuration("rans_sst", muscl=False, gradient=WLS)
            cfg.update(CONV_NUM_METHOD_FLOW=scheme, MUSCL_TURB="YES")
            yield f"{scheme} SST with scalar MUSCL", cfg, None

    for scheme in ("HLLC", "MSW"):
        cfg = configuration("rans_sst", gradient=WLS, reconstruction=GG)
        cfg.update(CONV_NUM_METHOD_FLOW=scheme, MUSCL_KAPPA_FLOW=0.333333333333)
        yield f"{scheme} SST U-MUSCL", cfg, None

    with tempfile.TemporaryDirectory() as folder:
        mesh = Path(folder) / "sector.su2"
        points = write_sector(mesh, 3)
        for model in ("euler", "navier_stokes", "rans_sa", "rans_sst"):
            for r in (GG, WLS, LS):
                g = WLS if r == WLS else GG
                cfg = configuration(model, gradient=g, reconstruction=r)
                cfg.pop("MARKER_SYM", None)
                cfg.update(MARKER_PERIODIC=periodic_box()["MARKER_PERIODIC"], MARKER_FAR="(x_minus,x_plus,z_plus)")
                yield f"ROE {model} {r} translation", cfg, None
                cfg = rotational_case(mesh, 3, model, "EULER_IMPLICIT")
                cfg.update(MUSCL_FLOW="YES", SLOPE_LIMITER_FLOW=VENKAT, NUM_METHOD_GRAD=g, NUM_METHOD_GRAD_RECON=r)
                if model.startswith("rans"):
                    cfg.update(MUSCL_TURB="YES", SLOPE_LIMITER_TURB=VENKAT)
                yield f"ROE {model} {r} rotation", cfg, points
                if r == WLS and model == "rans_sst":
                    for scheme in ("AUSM", "AUSMPLUSUP", "HLLC", "SW"):
                        yield f"{scheme} SST rotation", dict(cfg, CONV_NUM_METHOD_FLOW=scheme), points

    for scheme in UPWIND + CENTERED:
        cfg = options("rans_sst_unsteady")
        cfg.update(CONV_NUM_METHOD_FLOW=scheme, NUM_METHOD_GRAD=WLS)
        if scheme in CENTERED:
            cfg.update(MUSCL_FLOW="NO")
        else:
            cfg.update(NUM_METHOD_GRAD_RECON=LS)
        yield f"{scheme} SST BDF2", cfg, None
        if scheme in CENTERED or scheme == "MSW":
            continue
        for model in ("navier_stokes", "euler"):
            cfg = configuration(model, gradient=WLS, reconstruction=GG)
            cfg.pop("MARKER_SYM", None)
            cfg.update(CONV_NUM_METHOD_FLOW=scheme, MARKER_PERIODIC=periodic_box()["MARKER_PERIODIC"],
                       MARKER_FAR="(x_minus,x_plus,z_plus)")
            yield f"{scheme} {model} translation", cfg, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    solver = args.solver.resolve()
    for count, (name, cfg, points) in enumerate(cases(), start=1):
        print(f"Checking {count} {name}", flush=True)
        check(solve(solver, cfg, None, sector_points=points), solve(solver, cfg, args.gpus, sector_points=points))
    print(f"PASS  {count} CUDA flux and gradient cases with {args.gpus} GPU(s)")


if __name__ == "__main__":
    main()
