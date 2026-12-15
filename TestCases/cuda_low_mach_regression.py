#!/usr/bin/env python3
"""Compare CUDA low-Mach terms, Roe dissipation and viscous symmetry to CPU SU2."""

import argparse
import math
from pathlib import Path
import tempfile

from cuda_extended_regression import check, options, periodic_box, rotational_case, solve, write_sector
from cuda_flux_regression import configuration, GG, WLS, UPWIND

VISCOUS = ("navier_stokes", "rans_sa", "rans_sst")
DISSIPATION = ("FD", "NTS", "FD_DUCROS", "NTS_DUCROS")
SYMMETRY = dict(MARKER_SYM="(y_minus,y_plus)", MARKER_FAR="(x_minus,x_plus,z_plus)")


def cases():
    for model in ("euler", *VISCOUS):
        # A low-Mach Euler box with zero sideslip requires a tighter linear
        # solve to suppress near-zero transverse modes on both CPU and GPU.
        cfg = configuration(model)
        cfg.update(MACH_NUMBER=0.08, LINEAR_SOLVER_ITER=32 if model == "euler" else 6)
        for prec, corr in (("YES", "NO"), ("NO", "YES"), ("YES", "YES")):
            yield f"{model} PREC={prec} CORR={corr}", dict(cfg, LOW_MACH_PREC=prec, LOW_MACH_CORR=corr), None
        cfg = configuration(model, implicit=False, reconstruction=GG, limiter="VAN_ALBADA_EDGE")
        cfg.update(MACH_NUMBER=0.05, LOW_MACH_CORR="YES", MUSCL_KAPPA_FLOW=0.25)
        yield f"{model} explicit low Mach", cfg, None

    for flux in UPWIND:
        cfg = configuration("rans_sst")
        cfg.update(MACH_NUMBER=0.08, LOW_MACH_CORR="YES", CONV_NUM_METHOD_FLOW=flux)
        yield f"SST {flux} correction", cfg, None

    for model in VISCOUS:
        for implicit in (False, True):
            for grad in (GG, WLS):
                cfg = configuration(model, implicit=implicit, gradient=grad, reconstruction=grad)
                cfg.update(**SYMMETRY)
                yield f"{model} symmetry {grad} implicit={implicit}", cfg, None
            cfg = configuration(model, implicit=implicit, muscl=False)
            cfg.update(MARKER_EULER="(y_minus,y_plus)", MARKER_FAR="(x_minus,x_plus,z_plus)",
                       MARKER_MONITORING="(z_minus,y_minus)")
            yield f"{model} monitored slip implicit={implicit}", cfg, None
            cfg = configuration(model, implicit=implicit)
            cfg.pop("SIDESLIP_ANGLE", None)
            cfg.update(MESH_FORMAT="RECTANGLE", MESH_BOX_SIZE="(13,9,1)", MARKER_HEATFLUX="(y_minus,0)",
                       MARKER_MONITORING="(y_minus)", MARKER_FAR="(x_minus,x_plus)", MARKER_SYM="(y_plus)")
            yield f"{model} 2D symmetry implicit={implicit}", cfg, None
            for kind in DISSIPATION:
                cfg = configuration(model, implicit=implicit)
                # Exercise non-saturated FD and NTS blending on this small mesh.
                cfg.update(REYNOLDS_NUMBER=50000, DES_CONST=0.018, ROE_LOW_DISSIPATION=kind, **SYMMETRY)
                if implicit:
                    cfg.update(WRT_RESTART_COMPACT="NO",
                               VOLUME_OUTPUT="(COORDINATES,SOLUTION,ROE_DISSIPATION)")
                yield f"{model} {kind} implicit={implicit}", cfg, None
        for flux in ("JST", "JST_KE"):
            cfg = configuration(model, muscl=False)
            cfg.update(CONV_NUM_METHOD_FLOW=flux, LOW_MACH_PREC="YES", MACH_NUMBER=0.12, **SYMMETRY)
            yield f"{model} {flux} symmetry preconditioned", cfg, None
        cfg = configuration(model, gradient=WLS)
        cfg.update(MACH_NUMBER=0.1, LOW_MACH_PREC="YES", LOW_MACH_CORR="YES", ROE_LOW_DISSIPATION="FD_DUCROS",
                   REYNOLDS_NUMBER=50000, ROE_KAPPA=0.4, MAX_ROE_TURKEL_PREC=0.5, **SYMMETRY)
        yield f"{model} low Mach with FD_DUCROS", cfg, None
        cfg = configuration(model)
        cfg.update(MARKER_PERIODIC=periodic_box()["MARKER_PERIODIC"], MARKER_FAR="(x_minus,x_plus)",
                   MARKER_SYM="(z_plus)", LOW_MACH_PREC="YES", ROE_LOW_DISSIPATION="NTS_DUCROS", DES_CONST=0.02)
        yield f"{model} periodic symmetry", cfg, None

    with tempfile.TemporaryDirectory() as folder:
        mesh = Path(folder) / "sector.su2"
        points = write_sector(mesh, 3)
        for model in VISCOUS:
            cfg = rotational_case(mesh, 3, model, "EULER_IMPLICIT")
            cfg.update(MARKER_FAR="(outer)", MARKER_SYM="(caps)", MUSCL_FLOW="YES", LOW_MACH_CORR="YES",
                       NUM_METHOD_GRAD_RECON=WLS, ROE_LOW_DISSIPATION="FD_DUCROS")
            yield f"{model} rotation with symmetry", cfg, points

        for model in VISCOUS:
            cfg = rotational_case(mesh, 3, model, "EULER_IMPLICIT")
            del cfg["MARKER_PERIODIC"]
            cfg.update(MARKER_SYM="(start,end,caps)", MARKER_FAR="(outer)", MUSCL_FLOW="YES",
                       NUM_METHOD_GRAD=WLS, NUM_METHOD_GRAD_RECON=WLS)
            yield f"{model} oblique symmetry", cfg, points

    yield "SST low-Mach example", options("rans_sst_low_mach"), None
    cfg = options("rans_sst_unsteady")
    cfg.update(LOW_MACH_PREC="YES", LOW_MACH_CORR="YES", ROE_LOW_DISSIPATION="NTS_DUCROS",
               DES_CONST=0.018, MACH_NUMBER=0.1, **SYMMETRY)
    yield "SST BDF2 symmetry", cfg, None
    cfg = options("navier_stokes_channel")
    cfg.update(MARKER_FAR="(z_plus)", MARKER_SYM="(y_minus,y_plus)", LOW_MACH_PREC="YES")
    yield "isothermal channel symmetry", cfg, None


def check_normal_momentum(name, result):
    """All y-symmetric box cases use 13 x 9 x 7 nodes, including BDF2 snapshots."""
    for filename, field in result.items():
        if filename == "history.csv":
            continue
        for side in (0.0, 0.8):
            normal = [abs(m) for y, m in zip(field["y"], field["Momentum_y"]) if math.isclose(y, side)]
            if len(normal) != 13 * 7 or max(normal) > 1e-12:
                raise RuntimeError(f"{name} nonzero or missing normal momentum on y={side} in {filename}")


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
        if "ROE_DISSIPATION" in cfg.get("VOLUME_OUTPUT", ""):
            field = ref["restart_flow.csv"]["Roe_Dissipation"]
            if not (0 <= min(field) < max(field) <= 1):
                raise RuntimeError(f"{name} sensor is constant or out of bounds")
        if cfg.get("ROE_LOW_DISSIPATION") == "FD_DUCROS" and cfg["TIME_DISCRE_FLOW"] == "EULER_EXPLICIT":
            # An ulp in free-stream Mach must not switch on shock sensing in uniform flow.
            perturbed = dict(cfg, MACH_NUMBER=math.nextafter(float(cfg["MACH_NUMBER"]), math.inf))
            check(ref, solve(solver, perturbed, None))
        for n in args.gpus:
            gpu = solve(solver, cfg, n, sector_points=points)
            check(ref, gpu)
            if cfg.get("MARKER_SYM") == SYMMETRY["MARKER_SYM"]:
                check_normal_momentum(name, gpu)

    for cfg, reason in (
        (dict(configuration("euler", implicit=False), LOW_MACH_PREC="YES"), "LOW_MACH_PREC requires"),
        (dict(configuration("rans_sa", muscl=False), LOW_MACH_CORR="YES"), "LOW_MACH_CORR requires"),
        (dict(configuration("euler"), ROE_LOW_DISSIPATION="FD"), "ROE_LOW_DISSIPATION requires"),
        (dict(configuration("rans_sst"), CONV_NUM_METHOD_FLOW="HLLC", ROE_LOW_DISSIPATION="NTS"),
         "ROE_LOW_DISSIPATION requires"),
    ):
        solve(solver, cfg, args.gpus[0], reject=reason)
    print(f"PASS  {count} low-Mach, Roe dissipation and symmetry cases per GPU count {args.gpus}, 4 option checks")


if __name__ == "__main__":
    main()
