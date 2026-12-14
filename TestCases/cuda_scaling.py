#!/usr/bin/env python3
"""Measure CPU / single-GPU / two-GPU scaling using only SU2 FlowIterTime(s)."""

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from cuda_extended_regression import options


def measure(directory, exe, cfg, devices, threads):
    directory.mkdir(parents=True, exist_ok=False)
    flag = "YES" if devices else "NO"
    config = dict(cfg, ENABLE_CUDA=flag, CUDA_FLOW=flag)
    (directory / "run.cfg").write_text("".join(f"{key}= {value}\n" for key, value in config.items()))
    env = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="true", SU2_CUDA_GPUS=str(max(1, devices)))
    if not devices:
        env["CUDA_VISIBLE_DEVICES"] = ""
    log = directory / "out.log"
    with log.open("w") as stream:
        subprocess.run([str(exe), "-t", str(threads), "run.cfg"], cwd=directory, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=600, check=True)
    output = log.read_text()
    if ("CUDA resident" in output) != bool(devices) or ("CUDA partitions: 2" in output) != (devices == 2):
        raise RuntimeError(f"Unexpected backend in {log}")
    with (directory / "history.csv").open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        header = [key.strip() for key in next(reader)]
        rows = [dict(zip(header, map(float, row))) for row in reader if row]
    if len(rows) != cfg["ITER"] or any(row["Inner_Iter"] != i for i, row in enumerate(rows)):
        raise RuntimeError(f"Incomplete iteration history in {directory}")
    times = [row.pop("FlowIterTime(s)") for row in rows]
    if not all(t > 0 and math.isfinite(t) for t in times):
        raise RuntimeError("Missing or invalid iteration time")
    return sum(times), rows


def verify(ref, actual):
    for i, (a, b) in enumerate(zip(ref, actual)):
        if a.keys() != b.keys():
            raise RuntimeError("Inconsistent history fields")
        for key, x in a.items():
            y = b[key]
            if key.startswith("rms["):
                x, y = 10**x, 10**y
            if not (math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-10)):
                raise RuntimeError(f"Iteration {i}, {key} mismatch {x} versus {y}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, help="also time a prior two-GPU implementation")
    parser.add_argument("--model", choices=["euler", "rans_sst"], default="euler")
    parser.add_argument("--mesh", nargs=3, type=int, default=[65, 49, 33])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.steps, args.repeat, args.threads) < 1:
        parser.error("steps, repeat and threads must be positive")
    cfg = options(args.model + "_box")
    cfg.update(ITER=args.steps, MESH_BOX_SIZE=tuple(args.mesh), LINEAR_SOLVER_ITER=8, OUTPUT_PRECISION=15,
               HISTORY_OUTPUT="(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,LINSOL)", OUTPUT_FILES="(NONE)")
    exe = args.solver.resolve()
    cases = [("cpu", exe, 0), ("gpu1", exe, 1), ("gpu2", exe, 2)]
    if args.baseline:
        cases.append(("old2", args.baseline.resolve(), 2))
    results = {label: [] for label, _, _ in cases}
    ref = None
    for r in range(args.repeat):
        for label, binary, count in cases[::1 if r % 2 == 0 else -1]:
            duration, rows = measure(args.directory / f"{r+1}-{label}", binary, cfg, count, args.threads)
            print(f"{label} {r+1} {duration:.8f} s", flush=True)
            if ref is None:
                ref = rows
            verify(ref, rows)
            results[label].append(duration)
    times = {label: median(runs) for label, runs in results.items()}
    print(f"{args.model}, {math.prod(args.mesh)} nodes, {args.steps} steps, {args.threads} threads")
    print("Median seconds", times)
    for a, b in [("cpu", "gpu1"), ("cpu", "gpu2"), ("gpu1", "gpu2"), ("old2", "gpu2")]:
        if a in times:
            print(f"{a}/{b} {times[a]/times[b]:.3f}x")


if __name__ == "__main__":
    main()
