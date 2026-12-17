#!/usr/bin/env python3
"""Check indirect relVol requests, multizone FULLMG references and Python field metadata."""

import argparse
import csv
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BOX = """SOLVER= EULER
MESH_FORMAT= BOX
MESH_BOX_SIZE= (13,9,7)
MESH_BOX_LENGTH= (1.0,0.8,0.6)
MACH_NUMBER= 0.5
AOA= 4.0
MARKER_EULER= (z_minus)
MARKER_FAR= (x_minus,x_plus,z_plus)
MARKER_SYM= (y_minus,y_plus)
MARKER_MONITORING= (z_minus)
CFL_NUMBER= 3.0
CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= NO
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= JACOBI
LINEAR_SOLVER_ITER= 8
LINEAR_SOLVER_ERROR= 1E-6
OUTPUT_FILES= (RESTART_ASCII)
OUTPUT_PRECISION= 15
SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY)
"""
MASTER = """SOLVER= MULTIPHYSICS
CONFIG_LIST= (z0.cfg,z1.cfg)
MULTIZONE_MESH= NO
MESH_FORMAT= BOX
OUTER_ITER= 3
WRT_ZONE_HIST= YES
HISTORY_OUTPUT= (ITER,RMS_DENSITY_PER_VOLUME[0],RMS_RES_PER_VOLUME[1])
SCREEN_OUTPUT= (OUTER_ITER)
"""
MG = """MGLEVEL= 1
MGCYCLE= FULLMG_CYCLE
MG_MIN_MESHSIZE= 20
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def history(path):
    with path.open() as stream:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(stream, skipinitialspace=True)]


def run(exe, work, cfg, zone=None):
    work.mkdir()
    if zone:
        for i in range(2):
            (work / f"z{i}.cfg").write_text(BOX + zone)
    (work / "main.cfg").write_text(cfg)
    result = subprocess.run([exe, "main.cfg"], cwd=work, env=dict(os.environ, OMP_NUM_THREADS="1"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    require(result.returncode == 0, result.stdout[-2000:])
    return history(work / ("main.csv" if zone else "history.csv"))


def check_requests(exe, root):
    base = BOX + "ITER= 3\n"
    reference = run(exe, root / "explicit", base + "HISTORY_OUTPUT= (ITER,RMS_RES_PER_VOLUME)\n")
    expected = [row["relVol[Rho]"] for row in reference]
    require(len(expected) == 3 and expected[0] == 0 and expected[-1] < -0.1, "Invalid BOX reference")
    for key, cfg in (
        ("q", "CUSTOM_OUTPUTS= 'q : Function{RMS_DENSITY_PER_VOLUME}'\nHISTORY_OUTPUT= (ITER,CUSTOM)\n"),
        ("ComboObj", "OBJECTIVE_FUNCTION= CUSTOM_OBJFUNC\nCUSTOM_OBJFUNC= 'RMS_DENSITY_PER_VOLUME'\n"
                     "HISTORY_OUTPUT= (ITER,COMBO)\n"),
    ):
        rows = run(exe, root / key, base + cfg)
        require([r[key] for r in rows] == expected, f"Incorrect indirect request for {key}")
        require((root / key / "restart.csv").read_bytes() == (root / "explicit/restart.csv").read_bytes(),
                f"{key} changed the solution")

    rows = run(exe, root / "driver", MASTER, "INNER_ITER= 1\nHISTORY_OUTPUT= (ITER,RMS_RES)\n")
    require(len(rows) == len(expected), "Incomplete driver history")
    for i in range(2):
        for row, value in zip(rows, expected):
            require(math.isclose(row[f"relVol[Rho][{i}]"], value, abs_tol=1e-8), f"Driver missed zone {i}")
    print("Custom history, objective and driver-only field/group requests passed")


def check_fullmg(exe, root):
    for inner, startup in ((2, 100), (6, 3)):
        work = root / f"mg_{inner}"
        zone = MG + f"INNER_ITER= {inner}\nMG_STARTUP_ITER= {startup}\nHISTORY_OUTPUT= (ITER,RMS_RES_PER_VOLUME)\n"
        rows = run(exe, work, MASTER, zone)
        values = [row["relVol[Rho]"] for row in history(work / "history_0.csv")]
        require(len(rows) == 3 and len(values) == 3 * inner, "Incomplete FULLMG history")
        zeros = [i for i, value in enumerate(values) if value == 0]
        require(zeros == ([0] if startup > inner else [0, startup]), f"Unexpected FULLMG resets at {zeros}")
        for row, last in zip(rows, values[inner-1::inner]):
            require(math.isclose(row["relVol[Rho][0]"], last, abs_tol=1e-8), "Driver lost the active sample")
    print("FULLMG outer iteration continuity and level change passed")


def check_map(root):
    # Run the generator in isolation. It normally rewrites the checked-in Python module.
    target = Path("SU2_PY/SU2/io/historyMap.py")
    (root / target).parent.mkdir(parents=True)
    (root / "SU2_CFD").symlink_to(ROOT / "SU2_CFD", target_is_directory=True)
    subprocess.run([sys.executable, str(ROOT / "SU2_PY/updateHistoryMap.py")], check=True,
                   env=dict(os.environ, SU2_HOME=str(root)), stdout=subprocess.DEVNULL)
    generated = runpy.run_path(str(root / target))["history_header_map"]
    checked = runpy.run_path(str(ROOT / target))["history_header_map"]
    names = {k for k in generated if k.endswith("_PER_VOLUME")}
    require(len(names) == 8 and names == {k for k in checked if k.endswith("_PER_VOLUME")}, "Missing relVol fields")
    for name in names:
        require(generated[name] == checked[name], f"Inconsistent Python field {name}")
    require(generated["BGS_ENTHALPY"]["TYPE"] == "RESIDUAL", "Wrapped registration was misread")
    print("Python history map matched all eight volume fields")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        check_map(Path(folder))
        check_requests(args.exe.resolve(), Path(folder))
        check_fullmg(args.exe.resolve(), Path(folder))
