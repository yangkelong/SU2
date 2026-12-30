#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Alternate two NEMO binaries on an implicit 200k-point AIR-5 box and compare their fields."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np

from cuda_nemo_regression import check, fields, history
from cuda_nemo_scaling import config, run, write_pulse


def execute(output, solver, pci, preconditioner, reference=None):
    case = config("1m", 25, True)
    dims = (100, 50, 40)
    opts = case.options
    for key in ("TIME_DOMAIN", "TIME_MARCHING", "UNST_CFL_NUMBER", "RESTART_ITER", "TIME_ITER",
                "TIME_STEP", "MAX_TIME", "HISTORY_WRT_FREQ_TIME"):
        del opts[key]
    opts.update(MESH_BOX_SIZE=str(dims), TIME_DISCRE_FLOW="EULER_IMPLICIT", LINEAR_SOLVER="FGMRES",
                LINEAR_SOLVER_PREC=preconditioner, LINEAR_SOLVER_ITER=6, LINEAR_SOLVER_ERROR=0,
                ITER=25, CFL_NUMBER=.15, OUTPUT_FILES="(PARAVIEW)", OUTPUT_WRT_FREQ=25,
                HISTORY_OUTPUT="(ITER,RMS_RES,LINSOL,CFL_NUMBER,LIFT,DRAG,FLOW_ITER_TIME,RMS_RES_PER_VOLUME)")
    output.mkdir(parents=True)
    write_pulse(output / "pulse.dat", dims)
    (output / "run.cfg").write_text("".join(f"{k}= {v}\n" for k, v in opts.items()))
    data = run(output, solver, True, None, None, 1, pci, 1, scheme="implicit")
    log = (output / "solver.log").read_text()
    check(f"FGMRES {preconditioner} " in log and "reduction=DETERMINISTIC" in log, "Unexpected linear solver")
    h = history(output, case)
    check(np.all(h["Linear_Solver_Iterations"] == 6), "Different linear budget")
    data["seconds"] = float(h["FlowIterTime(s)"].sum())
    data["final_hash"] = sha256((output / "field.vtu").read_bytes()).hexdigest()
    if reference:
        for file in ("run.cfg", "pulse.dat"):
            check((output / file).read_bytes() == (reference / file).read_bytes(), f"Different {file}")
        x, y = fields(reference / "field.vtu"), fields(output / "field.vtu")
        check(x.keys() == y.keys(), "Different fields")
        for key in ("", "connectivity", "types", "offsets"):
            check(np.array_equal(x[key], y[key]), "Different grids")
        data["scaled_error"] = max(float(np.max(abs(y[k]-v)) / max(1., np.max(abs(v))))
                                   for k, v in x.items() if v.dtype.kind == "f")
        h0 = history(reference, case)
        data["rms_error"] = max(float(np.max(abs(10.**v-10.**h[k])) / max(1., np.max(10.**v)))
                                for k, v in h0.items() if k.startswith("rms["))
        data["log_volume_error"] = max(float(np.max(abs(v-h[k]))) for k, v in h0.items() if k.startswith("relVol["))
        check(max(data["scaled_error"], data["rms_error"], data["log_volume_error"]) <= 1.e-9, "Numerical regression")
    (output / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--pci", required=True, help="Expected PCI bus ID of the GPU in CUDA_VISIBLE_DEVICES")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    check(args.repeats > 0 and not args.out.exists(), "Use a new folder and a positive repeat count")
    summary = {}
    for prec in ("JACOBI", "LU_SGS"):
        bins = {"baseline": args.baseline, "current": args.binary}
        runs = {key: [] for key in bins}
        for i in range(args.repeats):
            for tag in list(bins)[::(-1 if i % 2 else 1)]:
                ref = args.out / f"{prec}-baseline-0" if i or tag != "baseline" else None
                runs[tag].append(execute(args.out / f"{prec}-{tag}-{i}", bins[tag], args.pci, prec, ref))
        for tag, results in runs.items():
            check(len({r["final_hash"] for r in results}) == 1, f"{prec} {tag} not reproducible")
        times = {tag: statistics.median(x["seconds"] for x in group) for tag, group in runs.items()}
        summary[prec] = dict(medians=times, speedup=times["baseline"] / times["current"], results=runs)
        print(prec, times, summary[prec]["speedup"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
