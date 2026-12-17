#!/usr/bin/env python3
"""CPU regression for first-iterate-relative FV residuals per volume.

Run with python3 TestCases/volume_residual.py /path/to/SU2_CFD [--mpi mpiexec].
The solver must support OpenMP for --threads and MPI for --mpi.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

QUICK = Path(__file__).resolve().parents[1] / "QuickStart"


def run(exe, root, case, enabled, launcher=(), threads=1, first_order=False, custom=None):
    path = root / (case + ("_vol" if enabled else "_base") +
                   ("_mpi" if launcher else "") + ("_bdf1" if first_order else "") +
                   ("_custom" if custom else ""))
    path.mkdir()
    text = (QUICK / (case + "_cuda.cfg")).read_text()
    # Use the self-contained BOX meshes and force the CPU path.
    text = re.sub(r"^(ENABLE_CUDA|CUDA_FLOW)=.*\n", "", text, flags=re.M)
    text = re.sub(r"^(ITER|HISTORY_OUTPUT|SCREEN_OUTPUT|OUTPUT_PRECISION|MESH_BOX_SIZE)=.*\n",
                  "", text, flags=re.M)
    unsteady = "TIME_DOMAIN= YES" in text
    if first_order:
        text = text.replace("DUAL_TIME_STEPPING-2ND_ORDER", "DUAL_TIME_STEPPING-1ST_ORDER")
    if not unsteady:
        text += "\nITER= 3\n"
    text += "\nMESH_BOX_SIZE= (13,9,7)\nOUTPUT_PRECISION= 15\n"
    group = ", RMS_RES_PER_VOLUME" if enabled else ""
    if custom:
        text += f"CUSTOM_OUTPUTS= 'q : Function{{{custom}}}'\n"
        group += ", CUSTOM"
    text += f"HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF{group})\n"
    text += "SCREEN_OUTPUT= (INNER_ITER, RMS_DENSITY)\n"
    (path / "run.cfg").write_text(text)
    args = [*launcher, str(exe)]
    if threads > 1:
        args.extend(["-t", str(threads)])
    with (path / "log").open("w") as log:
        subprocess.run([*args, "run.cfg"], cwd=path, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(threads)))
    with (path / "history.csv").open() as stream:
        rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(stream, skipinitialspace=True)]
    assert len(rows) == (20 if unsteady else 3), (case, len(rows))
    if unsteady:
        assert [(r["Time_Iter"], r["Inner_Iter"]) for r in rows] == [(n, j) for n in range(5) for j in range(4)]
    fields = [key for key in rows[0] if key.startswith("relVol[")]
    if enabled:
        assert len(fields) == (7 if "sst" in case else 6 if "sa_" in case else 5), fields
        assert all(math.isfinite(row[k]) for row in rows for k in fields)
        assert all(r[k] == 0 for r in rows if r["Inner_Iter"] == 0 for k in fields)
        assert rows[1]["relVol[Rho]"] != 0
    else:
        assert not fields
    return rows, {f.name: f.read_bytes() for f in path.glob("restart*.csv")}


def main(root, args):
    exe = args.exe.resolve()
    for case in ("euler_box", "navier_stokes_box", "rans_sa_box", "rans_sst_unsteady"):
        base, originals = run(exe, root, case, False, threads=args.threads)
        vol, solutions = run(exe, root, case, True, threads=args.threads)
        assert originals and originals == solutions, case
        for row, monitored in zip(base, vol):
            for key, value in row.items():
                assert math.isclose(value, monitored[key], rel_tol=1e-11, abs_tol=1e-12), (case, key)
        print(case, len(vol), "rows, original histories and restart files matched", flush=True)
        # A custom function may be the only consumer of the residual.
        custom_fields = {"euler_box": ("DENSITY", "Rho"), "rans_sa_box": ("NU_TILDE", "nu"),
                         "rans_sst_unsteady": ("DISSIPATION", "w")}
        if case in custom_fields:
            field, label = custom_fields[case]
            custom, restarts = run(exe, root, case, False, threads=args.threads, custom=f"RMS_{field}_PER_VOLUME")
            assert originals == restarts
            assert any(row["q"] != 0 for row in custom), field
            for row, reference in zip(custom, vol):
                assert math.isclose(row["q"], reference[f"relVol[{label}]"], abs_tol=1e-11), (case, row)
            print(case, "custom-only residual matched", flush=True)
        if case == "euler_box":
            # Reference obtained from pointwise FV defects on the 13 x 9 x 7 box.
            # Dividing the global norm by a constant volume would give a different drop.
            assert math.isclose(vol[1]["relVol[Rho]"], -0.3954264243, abs_tol=1e-7)
        if case == "rans_sa_box" and args.mpi:
            # Explicit time stepping avoids partition-dependent implicit solver tolerances.
            parallel, _ = run(exe, root, case, True, [args.mpi, "-n", "2"])
            for actual, expected in zip(parallel, vol):
                for name in ("relVol[Rho]", "relVol[RhoE]", "relVol[nu]"):
                    assert math.isclose(actual[name], expected[name], abs_tol=1e-9), (case, name)
            print("MPI global box residuals matched", flush=True)
        if case == "rans_sst_unsteady":
            bdf1, _ = run(exe, root, case, True, first_order=True)
            # A residual increase must remain positive, not rebase to zero.
            assert bdf1[1]["relVol[Rho]"] > 0 and vol[1]["relVol[Rho]"] > 0
            assert bdf1[5]["relVol[Rho]"] < 0 and vol[5]["relVol[Rho]"] < 0
            print("BDF1 and BDF2 have full inner histories", len(bdf1), len(vol), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--mpi")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, help="Keep configs, histories, restarts and logs in a new directory")
    opts = parser.parse_args()
    if opts.out:
        opts.out.mkdir()
        main(opts.out, opts)
    else:
        with tempfile.TemporaryDirectory() as folder:
            main(Path(folder), opts)
