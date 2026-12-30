#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Cross-check outputs from single, HOST, MPI_DIRECT and NCCL NEMO regression directories."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from cuda_nemo_regression import check, fields, history, parity_cases, tests


def compare(case, left, right):
    """Compare point arrays in global order. MPI may permute the cell section."""
    for name in ("mesh.su2", "pulse_00000.csv", "pulse.csv"):
        if (left / name).exists() or (right / name).exists():
            check((left / name).read_bytes() == (right / name).read_bytes(), f"Different {name}")

    def inputs(path):
        return sorted(s for s in (path / "run.cfg").read_text().splitlines()
                      if not s.startswith(("ENABLE_CUDA=", "CUDA_FLOW=")))

    check(inputs(left) == inputs(right), "Different settings")
    files = sorted(p.name for p in left.glob("field*.vtu"))
    check(files and files == sorted(p.name for p in right.glob("field*.vtu")), "Different time levels")
    diff = {}
    for file in files:
        a, b = fields(left / file), fields(right / file)
        check(a.keys() == b.keys() and np.array_equal(a[""], b[""]), "Different fields or point order")
        for name, x in a.items():
            if name not in ("", "offsets", "types", "connectivity"):
                err = np.max(np.abs(x - b[name])) / max(1., np.max(np.abs(x)))
                diff[name] = max(diff.get(name, 0.), float(err))
    x, y = history(left, case), history(right, case)
    for key in ("Time_Iter", "Outer_Iter", "Inner_Iter"):
        check(np.array_equal(x[key], y[key]), "Different step numbering")
    rms = max(np.max(np.abs(10.**v - 10.**y[k])) / max(1., np.max(10.**v))
              for k, v in x.items() if k.startswith("rms["))
    loads = max(np.max(np.abs(x[k] - y[k])) for k in ("CL", "CD"))
    linear = np.count_nonzero(x["Linear_Solver_Iterations"] != y["Linear_Solver_Iterations"])
    return dict(field=max(diff, key=diff.get), error=max(diff.values()), rms=rms, loads=loads,
                linear=int(linear), samples=len(files))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    modes = ("single", "HOST", "MPI_DIRECT", "NCCL")
    reports = {m: json.loads((args.root / m / "summary.json").read_text()) for m in modes}
    check(len({s["binary_hash"] for s in reports.values()}) == 1, "Inconsistent binary versions")
    names = {r["case"] for r in reports["single"]["results"]}
    cases = {c.name: c for c in tests(False, spatial=True)}
    cases.update((c.name, c) for c in parity_cases())
    check(names and names <= cases.keys(), "Select a nonempty base, spatial or parity case list")
    rows = []
    for mode, report in reports.items():
        check(not report["failures"] and names == {r["case"] for r in report["results"]}, f"Failed/incomplete {mode}")
        if mode == "single":
            check(report["ranks"] == 1, "Expected single GPU")
            continue
        check(report["transport"] == mode and report["ranks"] == 2, "Expected two MPI processes")
        for name in sorted(names):
            case = cases[name]
            path = args.root / mode / name / "gpu"
            halos = re.findall(rf"\[CUDA_NEMO_MPI\] transport={mode} halo=(\d+)", (path / "solver.log").read_text())
            check(len(halos) >= 2 and all(int(v) > 0 for v in halos), f"No active halo in {path}")
            refs = {"CPU-1": ("single", "cpu"), "GPU-1": ("single", "gpu"), "CPU-2": (mode, "cpu")}
            if mode != "HOST":
                refs["HOST"] = ("HOST", "gpu")
            control = compare(case, args.root / "single" / name / "cpu", path.parent / "cpu")
            for ref, (directory, lane) in refs.items():
                result = compare(case, args.root / directory / name / lane, path)
                # Only classify a difference as partition-dependent if the
                # independent CPU-only change reproduces it. Coarse-grid
                # aggregation and local triangular solves both depend on ranks.
                local = case.options.get("MGLEVEL", 0) or case.options.get("LINEAR_SOLVER_PREC") in (
                    "ILU", "LU_SGS", "LINELET")
                same = ref in ("HOST", "CPU-2")
                passed = (result["error"] <= case.tol and max(result["rms"], result["loads"]) <= 10*case.tol
                          and result["linear"] == 0)
                partition = (not same and local and result["field"] == control["field"]
                             and abs(result["error"] - control["error"]) <= case.tol
                             and abs(result["rms"] - control["rms"]) <= 10*case.tol
                             and abs(result["loads"] - control["loads"]) <= 10*case.tol
                             and result["linear"] == control["linear"])
                status = "PASS" if passed else "PARTITION" if partition else "FAIL"
                rows.append(dict(case=name, mode=mode, reference=ref, **result,
                                 cpu_partition_error=control["error"], status=status))
    with (args.root / "cross.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for status in ("PASS", "PARTITION", "FAIL"):
        print(status, sum(r["status"] == status for r in rows))
    check(all(r["status"] != "FAIL" for r in rows), "See cross.csv for differences")


if __name__ == "__main__":
    main()
