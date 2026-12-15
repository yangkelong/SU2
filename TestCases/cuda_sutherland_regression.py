#!/usr/bin/env python3
"""Compare CUDA_FLOW Sutherland transport with CPU SU2 in 2D/3D and on multiple GPUs."""

import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import tempfile

QUICKSTART = Path(__file__).resolve().parents[1] / "QuickStart"
MODELS = ("navier_stokes", "rans_sa", "rans_sst")
STEPS = 12
SUTHERLAND = dict(VISCOSITY_MODEL="SUTHERLAND", MU_REF="1.716e-5", MU_T_REF="273.15",
                  SUTHERLAND_CONSTANT="110.4", CONDUCTIVITY_MODEL="CONSTANT_PRANDTL")


def options(name):
    result = {}
    for line in (QUICKSTART / f"{name}_cuda.cfg").read_text().splitlines():
        key, sep, value = line.partition("%")[0].partition("=")
        if sep:
            result[key.strip()] = value.strip()
    return result


def configuration(model, dim=3, implicit=True, wall="isothermal"):
    cfg = options(f"{model}_box")
    for key in list(cfg):
        if key.startswith("MARKER_") or key in ("SIDESLIP_ANGLE", "TIME_MARCHING"):
            del cfg[key]
    scheme = "EULER_IMPLICIT" if implicit else "EULER_EXPLICIT"
    cfg.update(SUTHERLAND)
    cfg.update(MESH_FORMAT="BOX" if dim == 3 else "RECTANGLE",
               MESH_BOX_SIZE="(13,9,7)" if dim == 3 else "(13,9,1)",
               MESH_BOX_LENGTH="(1.0,0.8,0.6)",
               TIME_DISCRE_FLOW=scheme, ITER=STEPS, CFL_NUMBER=0.15, CFL_ADAPT="NO",
               MUSCL_FLOW="NO", MUSCL_TURB="NO", SLOPE_LIMITER_FLOW="NONE",
               SLOPE_LIMITER_TURB="NONE", NUM_METHOD_GRAD="GREEN_GAUSS",
               LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI", LINEAR_SOLVER_ITER=8,
               LINEAR_SOLVER_ERROR="1e-8", REYNOLDS_NUMBER=50000 if model != "navier_stokes" else 5000,
               AOA=4.0, REF_AREA=0.8, OUTPUT_PRECISION=15, OUTPUT_FILES="(RESTART_ASCII)",
               WRT_RESTART_COMPACT="NO", RESTART_FILENAME="restart_flow",
               HISTORY_OUTPUT="(ITER,RMS_RES,AERO_COEFF,LINSOL,CFL_NUMBER)",
               VOLUME_OUTPUT="(COORDINATES,SOLUTION,PRIMITIVE,RESIDUAL,TIMESTEP)")
    if dim == 3:
        cfg.update(SIDESLIP_ANGLE=2.0, MARKER_FAR="(x_minus,x_plus,y_minus,y_plus,z_plus)")
        monitored = "z_minus"
    else:
        cfg.update(MARKER_FAR="(x_minus,x_plus,y_plus)")
        monitored = "y_minus"
    cfg["MARKER_MONITORING"] = f"({monitored})"
    if wall == "isothermal":
        cfg["MARKER_ISOTHERMAL"] = f"({monitored},340.0)"
    elif wall == "heat_flux":
        cfg["MARKER_HEATFLUX"] = f"({monitored},800.0)"
    elif wall == "heat_transfer":
        cfg["MARKER_HEATTRANSFER"] = f"({monitored},35.0,310.0)"
    else:
        raise ValueError(wall)
    if model != "navier_stokes":
        cfg["TIME_DISCRE_TURB"] = scheme
        cfg["CFL_REDUCTION_TURB"] = 0.8
    return cfg


def channel(model):
    cfg = options("navier_stokes_channel")
    if model != "navier_stokes":
        turbulent = options(f"{model}_box")
        for key in ("SOLVER", "KIND_TURB_MODEL", "SA_OPTIONS", "SST_OPTIONS", "CONV_NUM_METHOD_TURB",
                    "TIME_DISCRE_TURB", "CFL_REDUCTION_TURB", "PRANDTL_TURB"):
            if key in turbulent:
                cfg[key] = turbulent[key]
    cfg.update(SUTHERLAND)
    cfg.update(TIME_DISCRE_FLOW="EULER_IMPLICIT", TIME_DISCRE_TURB="EULER_IMPLICIT", ITER=STEPS,
               CFL_NUMBER=0.12, MUSCL_FLOW="NO", MUSCL_TURB="NO", OUTPUT_PRECISION=15,
               OUTPUT_FILES="(RESTART_ASCII)", WRT_RESTART_COMPACT="NO",
               HISTORY_OUTPUT="(ITER,RMS_RES,AERO_COEFF,LINSOL,CFL_NUMBER)",
               VOLUME_OUTPUT="(COORDINATES,SOLUTION,PRIMITIVE,RESIDUAL,TIMESTEP)")
    return cfg


def cases():
    for model in MODELS:
        for dim in (2, 3):
            for implicit in (False, True):
                name = f"{model} {dim}D {'implicit' if implicit else 'explicit'} isothermal"
                yield name, configuration(model, dim, implicit), 13 * 9 * (7 if dim == 3 else 1)
        yield f"{model} 3D total inlet and pressure outlet", channel(model), 13 * 9 * 7
    yield "NS 3D heat flux", configuration("navier_stokes", wall="heat_flux", implicit=False), 13 * 9 * 7
    yield "SA 3D convective wall", configuration("rans_sa", wall="heat_transfer"), 13 * 9 * 7
    constant = configuration("navier_stokes", 2, False)
    constant.update(VISCOSITY_MODEL="CONSTANT_VISCOSITY", MU_CONSTANT="1.7894e-5")
    yield "NS 2D constant-viscosity compatibility", constant, 13 * 9
    for kind in ("FD", "NTS", "FD_DUCROS", "NTS_DUCROS"):
        cfg = configuration("navier_stokes")
        cfg.update(ROE_LOW_DISSIPATION=kind, DES_CONST=0.018,
                   VOLUME_OUTPUT="(COORDINATES,SOLUTION,PRIMITIVE,RESIDUAL,TIMESTEP,ROE_DISSIPATION)")
        yield f"NS 3D Sutherland Roe {kind}", cfg, 13 * 9 * 7


def read_csv(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        header = [field.strip() for field in next(reader)]
        rows = [list(map(float, row)) for row in reader if row]
    if not rows or any(len(row) != len(header) for row in rows):
        raise RuntimeError(f"Invalid or empty CSV file: {path}")
    return {name: values for name, values in zip(header, zip(*rows))}


def solve(solver, cfg, gpus, points):
    cuda = gpus is not None
    env = os.environ.copy()
    if cuda:
        env["SU2_CUDA_GPUS"] = str(gpus)
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("SU2_CUDA_GPUS", None)
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        settings = dict(cfg, ENABLE_CUDA="YES" if cuda else "NO", CUDA_FLOW="YES" if cuda else "NO")
        (work / "run.cfg").write_text("".join(f"{key}= {value}\n" for key, value in settings.items()))
        result = subprocess.run([str(solver), "-t", "1", "run.cfg"], cwd=work, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise RuntimeError(f"SU2 failed with CUDA_FLOW={settings['CUDA_FLOW']}\n{result.stdout}")
        backend = "NAVIER_STOKES"
        if cfg["SOLVER"] == "RANS":
            backend = "RANS-SA" if cfg["KIND_TURB_MODEL"] == "SA" else "RANS-SST"
        if (f"CUDA resident {backend} (" in result.stdout) != cuda:
            raise RuntimeError(f"Wrong solver backend for {backend}\n{result.stdout}")
        if cuda and gpus > 1 and f"CUDA partitions: {gpus}" not in result.stdout:
            raise RuntimeError(f"Requested {gpus} GPUs were not used\n{result.stdout}")
        history = read_csv(work / "history.csv")
        if list(history["Inner_Iter"]) != list(range(STEPS)):
            raise RuntimeError("Missing or duplicated iterations")
        restart = read_csv(work / "restart_flow.csv")
        if list(restart["PointID"]) != list(range(points)):
            raise RuntimeError("Missing or reordered restart points")
        return history, restart


def compare(ref, actual, label, nts=False):
    if ref.keys() != actual.keys():
        raise RuntimeError(f"{label}: CPU/GPU column mismatch")
    for name, values in ref.items():
        # In the nearly uniform far field a 1-ulp Mach perturbation on CPU alone
        # moves the NTS diagnostic by ~5e-8. Keep all solution fields strict.
        atol = 1e-7 if nts and name == "Roe_Dissipation" else 1e-12
        for i, (a, b) in enumerate(zip(values, actual[name])):
            if name.startswith("rms["):
                a, b = 10**a, 10**b
            if not (math.isfinite(a) and math.isfinite(b) and
                    math.isclose(a, b, rel_tol=1e-8, abs_tol=atol)):
                raise RuntimeError(f"{label}: {name} row {i}, CPU {a}, GPU {b}")


def validate_physics(cfg, history, restart, label):
    viscosity = restart.get("Laminar_Viscosity")
    if not viscosity:
        raise RuntimeError(f"{label}: missing laminar viscosity output")
    if cfg["VISCOSITY_MODEL"] == "SUTHERLAND" and max(viscosity) - min(viscosity) <= 1e-12 * max(viscosity):
        raise RuntimeError(f"{label}: Sutherland viscosity did not respond to temperature")
    for field in ("Delta_Time", "Turb_Delta_Time"):
        if field in restart and min(restart[field]) <= 0:
            raise RuntimeError(f"{label}: nonpositive {field}")
    if "ROE_DISSIPATION" in cfg["VOLUME_OUTPUT"]:
        sensor = restart["Roe_Dissipation"]
        if not (0 <= min(sensor) < max(sensor) <= 1):
            raise RuntimeError(f"{label}: constant or out-of-range Roe sensor")
    if cfg["TIME_DISCRE_FLOW"] == "EULER_IMPLICIT" and min(history["Linear_Solver_Iterations"]) < 1:
        raise RuntimeError(f"{label}: implicit flow solve was skipped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path, help="CUDA-enabled SU2_CFD executable")
    parser.add_argument("--gpus", type=int, nargs="+", default=[1], help="GPU counts, e.g. --gpus 1 2")
    args = parser.parse_args()
    if min(args.gpus) < 1:
        parser.error("GPU counts must be positive")
    solver = args.solver.resolve()
    for number, (name, cfg, points) in enumerate(cases(), 1):
        print(f"Checking {number}: {name}", flush=True)
        cpu_history, cpu_restart = solve(solver, cfg, None, points)
        validate_physics(cfg, cpu_history, cpu_restart, name + " CPU")
        for count in args.gpus:
            gpu_history, gpu_restart = solve(solver, cfg, count, points)
            compare(cpu_history, gpu_history, f"{name}, {count} GPUs, history")
            compare(cpu_restart, gpu_restart, f"{name}, {count} GPUs, restart",
                    nts=cfg.get("ROE_LOW_DISSIPATION", "").startswith("NTS"))
            validate_physics(cfg, gpu_history, gpu_restart, f"{name}, {count} GPUs")
    print(f"PASS  {number} Sutherland/constant-transport cases with GPU counts {args.gpus}")


if __name__ == "__main__":
    main()
