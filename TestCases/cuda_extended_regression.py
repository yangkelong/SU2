#!/usr/bin/env python3
"""Compare periodic, open and thermal boundaries and time histories on CPU and one or more GPUs."""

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


def periodic_box():
    cfg = options("euler_box")
    del cfg["MARKER_SYM"]
    cfg.update(MESH_BOX_SIZE="(13,9,7)", ITER="12", CFL_NUMBER="0.18", OUTPUT_PRECISION="15",
               TIME_DISCRE_FLOW="EULER_EXPLICIT", OUTPUT_FILES="(RESTART_ASCII)", SIDESLIP_ANGLE="3.0",
               MARKER_PERIODIC="(y_minus,y_plus,0,0,0,0,0,0,0,0.8,0)")
    return cfg


def supersonic_cases():
    cfg = options("euler_box")
    cfg.update(MESH_BOX_SIZE="(13,9,7)", ITER="12", CFL_NUMBER="0.18", OUTPUT_PRECISION="15",
               OUTPUT_FILES="(RESTART_ASCII)", MARKER_FAR="(z_plus)")
    markers = dict(MARKER_SUPERSONIC_INLET="(x_minus,290.0,100000.0,645.0,0.0,12.0)",
                   MARKER_SUPERSONIC_OUTLET="(x_plus)", MACH_NUMBER="1.85")
    yield "Euler explicit supersonic", dict(cfg, TIME_DISCRE_FLOW="EULER_EXPLICIT", **markers)
    yield "Euler implicit supersonic", dict(cfg, **markers)
    ns = options("navier_stokes_channel")
    for key in ("INLET_TYPE", "MARKER_INLET", "MARKER_OUTLET"):
        del ns[key]
    yield "NS implicit supersonic", dict(ns, **markers)
    sst = options("rans_sst_unsteady")
    sst.update(MARKER_FAR=ns["MARKER_FAR"], INIT_OPTION="TD_CONDITIONS", FREESTREAM_OPTION="TEMPERATURE_FS",
               FREESTREAM_PRESSURE="101325", FREESTREAM_TEMPERATURE="288.15", **markers)
    yield "SST unsteady supersonic", sst
    sa = dict(sst, KIND_TURB_MODEL="SA", SA_OPTIONS="NONE")
    del sa["SST_OPTIONS"]
    del sa["SCREEN_OUTPUT"]
    yield "SA unsteady supersonic", sa


def viscous_periodic(model, mode):
    cfg = options(model + "_box")
    cfg.update(MARKER_FAR="(x_minus,x_plus,z_plus)", MARKER_PERIODIC=periodic_box()["MARKER_PERIODIC"],
               TIME_DISCRE_FLOW=mode, CFL_NUMBER=0.15, MUSCL_FLOW="NO", OUTPUT_PRECISION=15,
               ITER=10, LINEAR_SOLVER="FGMRES", LINEAR_SOLVER_PREC="JACOBI", LINEAR_SOLVER_ITER=8,
               SIDESLIP_ANGLE=2)
    if model.startswith("rans"):
        cfg.update(MUSCL_TURB="NO", TIME_DISCRE_TURB=mode)
    return cfg


def cases():
    for model in ("navier_stokes", "rans_sa", "rans_sst"):
        for mode in ("EULER_EXPLICIT", "EULER_IMPLICIT"):
            yield f"{model} {mode} translation", viscous_periodic(model, mode)
    yield "Euler explicit translation", periodic_box()
    yield "Euler implicit translation", dict(periodic_box(), TIME_DISCRE_FLOW="EULER_IMPLICIT")
    yield from supersonic_cases()
    rect = periodic_box()
    del rect["SIDESLIP_ANGLE"]
    rect.update(MESH_FORMAT="RECTANGLE", MESH_BOX_SIZE="(13,9,1)", MARKER_EULER="(y_minus)",
                MARKER_FAR="(y_plus)", MARKER_MONITORING="(y_minus)", MARKER_PLOTTING="(y_minus)",
                MARKER_PERIODIC="(x_minus,x_plus,0,0,0,0,0,0,1.0,0,0)", TIME_DISCRE_FLOW="EULER_IMPLICIT")
    yield "2D implicit streamwise translation", rect
    sup = dict(rect, MACH_NUMBER="1.85", MARKER_SUPERSONIC_INLET="(x_minus,290,100000,645,12,0)",
               MARKER_SUPERSONIC_OUTLET="(x_plus)", MUSCL_FLOW="YES", NUM_METHOD_GRAD="GREEN_GAUSS",
               SLOPE_LIMITER_FLOW="NONE")
    del sup["MARKER_PERIODIC"]
    yield "2D implicit supersonic MUSCL", sup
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


def write_sector(path, dim, split_caps=False):
    """Build a matching 30 degree annular sector about a displaced axis."""
    nr, nt, nz = 9, 13, (5 if dim == 3 else 1)
    plane = nr * nt
    points, cells = [], []
    faces = {name: [] for name in ("inner", "outer", "start", "end")}
    if dim == 3:
        faces["caps"] = []
        if split_caps:
            faces["upper"] = []
    for k in range(nz):
        for j in range(nt):
            theta = math.radians(30 * j / (nt - 1))
            for i in range(nr):
                r = 1 + 0.6 * i / (nr - 1)
                x = [0.3 + r * math.cos(theta), -0.2 + r * math.sin(theta), k * 0.1]
                a = len(points)
                points.append([*x[:dim], a])
                if i == nr - 1 or j == nt - 1 or (dim == 3 and k == nz - 1):
                    continue
                b, c, d = a + 1, a + 1 + nr, a + nr
                if dim == 2:
                    cells.append([9, a, b, c, d])
                else:
                    cells.append([12, a, b, c, d, a + plane, b + plane, c + plane, d + plane])
                    if k == 0:
                        faces["caps"].append([9, a, d, c, b])
                    if k == nz - 2:
                        faces["upper" if split_caps else "caps"].append([9, a + plane, b + plane, c + plane, d + plane])
                for active, name, l, h in [(i == 0, "inner", d, a), (i == nr - 2, "outer", b, c),
                                           (j == 0, "start", a, b), (j == nt - 2, "end", c, d)]:
                    if active:
                        faces[name].append([3, l, h] if dim == 2 else [9, l, h, h + plane, l + plane])
    with path.open("w") as stream:
        print("NDIME=", dim, file=stream)
        print("NELEM=", len(cells), file=stream)
        for i, cell in enumerate(cells):
            print(*cell, i, file=stream)
        print("NPOIN=", len(points), file=stream)
        for point in points:
            print(*point, file=stream)
        print("NMARK=", len(faces), file=stream)
        for name, boundary in faces.items():
            print("MARKER_TAG=", name, file=stream)
            print("MARKER_ELEMS=", len(boundary), file=stream)
            for face in boundary:
                print(*face, file=stream)
    return len(points)


def rotational_case(mesh, dim, model, mode):
    cfg = options(model + "_box")
    cfg.pop("MARKER_SYM", None)
    cfg.pop("SIDESLIP_ANGLE", None)
    cfg.update(MESH_FORMAT="SU2", MESH_FILENAME=str(mesh), ITER=10, TIME_DISCRE_FLOW=mode, CFL_NUMBER=0.1,
               MARKER_PERIODIC="(start,end,0.3,-0.2,0,0,0,30,0,0,0)", MARKER_MONITORING="(inner)",
               MARKER_PLOTTING="(inner)", MARKER_FAR="(outer,caps)" if dim == 3 else "(outer)",
               OUTPUT_PRECISION=15, OUTPUT_FILES="(RESTART_ASCII)", MUSCL_FLOW="NO", LINEAR_SOLVER="FGMRES",
               LINEAR_SOLVER_PREC="JACOBI", LINEAR_SOLVER_ITER=8)
    if model == "euler":
        cfg["MARKER_EULER"] = "(inner)"
    else:
        cfg["MARKER_HEATFLUX"] = "(inner,0)"
    if model.startswith("rans"):
        cfg.update(MUSCL_TURB="NO", TIME_DISCRE_TURB=mode)
    return cfg


def solve(solver, cfg, devices, reject=None, sector_points=None, linear=False):
    flag = "YES" if devices is not None else "NO"
    env = dict(os.environ, SU2_CUDA_GPUS=str(devices))
    if devices is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        settings = dict(cfg, CUDA_FLOW=flag, ENABLE_CUDA=flag)
        settings["HISTORY_OUTPUT"] = "(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,CFL_NUMBER)"
        if linear:
            settings["HISTORY_OUTPUT"] = "(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,CFL_NUMBER,LINSOL)"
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
        planar = cfg["MESH_FORMAT"] == "RECTANGLE"
        points = sector_points or 13 * 9 * (1 if planar else 7)
        for name, data in files.items():
            if name != "history.csv" and list(data["PointID"]) != list(range(points)):
                raise RuntimeError(f"Incomplete restart {name}")
            if name != "history.csv" and "MARKER_PERIODIC" in cfg and not sector_points:
                # A nonzero transverse velocity makes reversing the implicit owner observable.
                sides = {}
                axis, length, pair_count = ("x", 1.0, 9) if planar else ("y", 0.8, 13 * 7)
                for i, coord in enumerate(data[axis]):
                    if math.isclose(coord, 0.0) or math.isclose(coord, length):
                        key = data["y"][i] if planar else (data["x"][i], data["z"][i])
                        sides.setdefault(key, []).append(i)
                if len(sides) != pair_count or any(len(pair) != 2 for pair in sides.values()):
                    raise RuntimeError("Missing periodic pairs")
                for i, j in sides.values():
                    for key in CONSERVATIVE + (() if planar else ("Momentum_z",)):
                        if not math.isclose(data[key][i], data[key][j], rel_tol=1e-12, abs_tol=1e-14):
                            raise RuntimeError(f"Periodic {key} mismatch at points {i}, {j}")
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
    for dim in (2, 3):
        with tempfile.TemporaryDirectory() as folder:
            mesh = Path(folder) / "sector.su2"
            points = write_sector(mesh, dim)
            for model in ("euler", "navier_stokes", "rans_sa", "rans_sst"):
                for mode in ("EULER_EXPLICIT", "EULER_IMPLICIT"):
                    print(f"Checking {dim}D {model} {mode} rotation", flush=True)
                    cfg = rotational_case(mesh, dim, model, mode)
                    check(solve(solver, cfg, None, sector_points=points),
                          solve(solver, cfg, args.gpus, sector_points=points))
    print("Checking 2D airfoil on an unstructured mesh", flush=True)
    cpu, gpu = [run(solver, "EULER_IMPLICIT", enabled, muscl=True) for enabled in (False, True)]
    compare(cpu[0], gpu[0], HISTORY)
    compare(cpu[1], gpu[1], CONSERVATIVE)
    if args.gpus > 1:
        # Cross the second Gram-Schmidt pass and leave inactive columns after convergence.
        print("Checking distributed FGMRES early convergence", flush=True)
        cpu, gpu = [run(solver, "EULER_IMPLICIT", enabled, limit=32, tolerance=1e-8)
                    for enabled in (False, True)]
        compare(cpu[0], gpu[0], HISTORY + ("Linear_Solver_Iterations", "LinSolRes"))
        compare(cpu[1], gpu[1], CONSERVATIVE)
        if not any(5 < row["Linear_Solver_Iterations"] < 32 for row in gpu[0]):
            raise RuntimeError("Expected distributed FGMRES to converge after reorthogonalization")
    cfg = options("rans_sst_unsteady")
    solve(solver, dict(cfg, UNST_CFL_NUMBER="1"), args.gpus, "Unsteady CUDA_FLOW")
    solve(solver, cfg, 0, "SU2_CUDA_GPUS")
    for scheme in ("JST", "JST_KE", "MSW"):
        cfg = dict(periodic_box(), CONV_NUM_METHOD_FLOW=scheme)
        check(solve(solver, cfg, None), solve(solver, cfg, args.gpus))
    solve(solver, dict(options("euler_box"), CONV_NUM_METHOD_FLOW="AUSMPLUSUP", USE_ACCURATE_FLUX_JACOBIANS="YES"),
          args.gpus, "CUDA_FLOW AUSMPLUSUP")
    if args.gpus > 1:
        os.environ["SU2_CUDA_PARTITION"] = "INVALID"
        solve(solver, periodic_box(), args.gpus, "SU2_CUDA_PARTITION")
    print(f"PASS  extended CUDA flow regression with {args.gpus} GPU(s)")


if __name__ == "__main__":
    main()
