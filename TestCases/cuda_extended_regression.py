#!/usr/bin/env python3
"""Compare open/thermal boundaries and time histories on CPU and one or more GPUs."""

import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
import tempfile

from cuda_flow_regression import QUICKSTART, run, compare, HISTORY, CONSERVATIVE


def options(case):
    config = {}
    for line in (QUICKSTART / f"{case}_cuda.cfg").read_text().splitlines():
        key, sep, value = line.partition("%")[0].partition("=")
        if sep:
            config[key.strip()] = value.strip()
    return config


def cases():
    channel = options("navier_stokes_channel")
    yield "NS total inlet, pressure outlet and isothermal wall", channel
    # Compressible MASS_FLOW prescribes density and speed, not total mass per second.
    # The non-unit, oblique vector distinguishes normalization from INLET_USE_NORMAL.
    mass = dict(INLET_TYPE="MASS_FLOW", MARKER_INLET="(x_minus, 1.18, 149.0, 2.0, 0.12, -0.04)")
    yield "NS oblique mass-flow inlet", dict(channel, **mass)
    ns = options("navier_stokes_box")
    ns.update(CFL_NUMBER="0.18", ITER="10", OUTPUT_PRECISION="15")
    yield "NS heat flux", dict(ns, MARKER_HEATFLUX="(z_minus,800.0)")
    yield "NS integrated heat flux", dict(ns, MARKER_HEATFLUX="(z_minus,640.0)", INTEGRATED_HEATFLUX="YES")
    del ns["MARKER_HEATFLUX"]
    yield "NS convective wall", dict(ns, MARKER_HEATTRANSFER="(z_minus,35.0,310.0)")

    sst = options("rans_sst_unsteady")
    yield "SST implicit BDF2 MUSCL", sst
    explicit = dict(TIME_DISCRE_TURB="EULER_EXPLICIT", TIME_DISCRE_FLOW="EULER_EXPLICIT")
    yield "SST explicit BDF1 MUSCL", dict(sst, TIME_MARCHING="DUAL_TIME_STEPPING-1ST_ORDER", **explicit)
    inlet = {key: channel[key] for key in ("MARKER_INLET", "MARKER_OUTLET", "MARKER_FAR", "INLET_TYPE",
                                          "INIT_OPTION", "FREESTREAM_OPTION", "FREESTREAM_PRESSURE",
                                          "FREESTREAM_TEMPERATURE")}
    yield "SST BDF2 inlet and outlet", dict(sst, **inlet)
    mass_inlet = dict(inlet, **mass)
    yield "SST BDF2 mass-flow inlet", dict(sst, **mass_inlet)
    sa = dict(sst, KIND_TURB_MODEL="SA", SA_OPTIONS="NONE", TIME_MARCHING="DUAL_TIME_STEPPING-1ST_ORDER")
    del sa["SST_OPTIONS"]
    del sa["SCREEN_OUTPUT"]
    yield "SA implicit BDF1 MUSCL", sa
    yield "SA BDF1 inlet and outlet", dict(sa, **inlet)
    yield "SA BDF1 normal mass-flow inlet", dict(sa, INLET_USE_NORMAL="YES", **mass_inlet)
    yield "SA explicit BDF2 MUSCL", dict(sa, TIME_MARCHING=sst["TIME_MARCHING"], **explicit)

    del channel["ITER"]
    channel.update(TIME_DOMAIN="YES", TIME_MARCHING="TIME_STEPPING", TIME_ITER="5",
                   TIME_STEP="0.001", UNST_CFL_NUMBER="0", MAX_TIME="1", OUTPUT_WRT_FREQ="2",
                   HISTORY_WRT_FREQ_INNER="1")
    yield "NS direct time stepping", channel
    euler = options("euler_box")
    del euler["ITER"]
    euler.update(TIME_DOMAIN="YES", TIME_MARCHING="TIME_STEPPING", TIME_ITER="5", TIME_STEP="0.001",
                 UNST_CFL_NUMBER="0", MAX_TIME="1", OUTPUT_FILES="(RESTART_ASCII)", OUTPUT_WRT_FREQ="2",
                 HISTORY_WRT_FREQ_INNER="1", HISTORY_OUTPUT="(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF)",
                 MESH_BOX_SIZE="(13,9,7)", CFL_NUMBER="0.18", OUTPUT_PRECISION="15",
                 MARKER_INLET=inlet["MARKER_INLET"], MARKER_OUTLET=inlet["MARKER_OUTLET"], MARKER_FAR="(z_plus)")
    yield "Euler direct time stepping", euler
    yield "Euler explicit mass-flow inlet", dict(euler, TIME_DISCRE_FLOW="EULER_EXPLICIT", **mass)
    yield "Euler explicit BDF2", dict(euler, TIME_MARCHING=sst["TIME_MARCHING"], TIME_STEP="1e-5",
                                     INNER_ITER="4", TIME_DISCRE_FLOW="EULER_EXPLICIT")


def solve(solver, cfg, devices, reject=None):
    flag = "YES" if devices is not None else "NO"
    env = dict(os.environ, SU2_CUDA_GPUS=str(devices))
    if devices is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        settings = dict(cfg, CUDA_FLOW=flag, ENABLE_CUDA=flag)
        settings["HISTORY_OUTPUT"] = "(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,CFL_NUMBER)"
        (work / "run.cfg").write_text("".join(f"{key}= {value}\n" for key, value in settings.items()))
        result = subprocess.run([str(solver), "-t", "1", "run.cfg"], cwd=work, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if reject:
            if not result.returncode or reject not in result.stdout:
                raise RuntimeError(f"Expected rejection containing {reject}\n{result.stdout}")
            return
        if result.returncode or ("CUDA resident" in result.stdout) != bool(devices):
            raise RuntimeError(result.stdout)
        if devices and devices > 1 and f"CUDA partitions: {devices}" not in result.stdout:
            raise RuntimeError("Requested device count was not used")

        files = {}
        for path in sorted(work.glob("*.csv")):
            with path.open(newline="") as stream:
                reader = csv.reader(stream, skipinitialspace=True)
                header = [s.strip() for s in next(reader)]
                rows = [list(map(float, row)) for row in reader if row]
                if not rows or any(len(row) != len(header) for row in rows):
                    raise RuntimeError(f"Invalid CSV in {path}")
                files[path.name] = dict(zip(header, zip(*rows)))
        h = files["history.csv"]
        steps = int(cfg.get("TIME_ITER", 1))
        inner = int(cfg.get("ITER", cfg.get("INNER_ITER", 1)))
        if list(zip(h["Time_Iter"], h["Inner_Iter"])) != [(t, i) for t in range(steps) for i in range(inner)]:
            raise RuntimeError("Missing or duplicated time step or pseudo-iteration")
        if not all(math.isfinite(t) and t > 0 for t in h.pop("FlowIterTime(s)")):
            raise RuntimeError("Invalid iteration timing")
        if len(files) < (4 if steps > 1 else 2):
            raise RuntimeError("Missing restart output")
        for name, data in files.items():
            if name != "history.csv" and list(data["PointID"]) != list(range(13 * 9 * 7)):
                raise RuntimeError(f"Incomplete restart {name}")
        return files


def check(ref, gpu):
    if gpu.keys() != ref.keys():
        raise RuntimeError("CPU and GPU wrote different files")
    for name, fields in ref.items():
        if fields.keys() != gpu[name].keys():
            raise RuntimeError(f"Column mismatch in {name}")
        for key, values in fields.items():
            for i, (a, b) in enumerate(zip(values, gpu[name][key])):
                if key.startswith("rms["):
                    a, b = 10**a, 10**b
                if not (math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12)):
                    raise RuntimeError(f"{name} {key} row {i} differs, CPU {a}, GPU {b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    solver = args.solver.resolve()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    os.environ["SU2_CUDA_GPUS"] = str(args.gpus)
    for title, cfg in cases():
        print(f"Checking {title}", flush=True)
        check(solve(solver, cfg, None), solve(solver, cfg, args.gpus))
    print("Checking 2D airfoil on an unstructured mesh", flush=True)
    cpu, gpu = [run(solver, "EULER_IMPLICIT", enabled, muscl=True) for enabled in (False, True)]
    compare(cpu[0], gpu[0], HISTORY)
    compare(cpu[1], gpu[1], CONSERVATIVE)
    cfg = options("rans_sst_unsteady")
    solve(solver, dict(cfg, UNST_CFL_NUMBER="1"), args.gpus, "Unsteady CUDA_FLOW")
    solve(solver, cfg, 0, "SU2_CUDA_GPUS")
    print(f"PASS  extended CUDA flow regression with {args.gpus} GPU(s)")


if __name__ == "__main__":
    main()
