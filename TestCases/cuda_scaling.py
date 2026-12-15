#!/usr/bin/env python3
"""Measure CPU / single-GPU / multi-GPU scaling using only SU2 FlowIterTime(s)."""

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from cuda_extended_regression import options


# Decrease/increase factors, lower/upper bounds, linear target and start iteration.
ILU_ADAPT = (0.5, 1.1, 0.2, 0.8, 0.1, 2)


def measure(directory, exe, cfg, devices, threads, elapsed=None):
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
    expected = [f"CUDA partitions: {devices}"] if devices > 1 else []
    actual = [line.strip() for line in output.splitlines() if line.strip().startswith("CUDA partitions:")]
    if ("CUDA resident" in output) != bool(devices) or actual != expected:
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
    if elapsed is not None:
        elapsed.extend(times)
    return sum(times), rows


def terminal_cfl(rows):
    """Replay the last CFL decision for the uniform Euler ILU preset, before the history wraps."""
    decrease, increase, lower, upper, target, start = ILU_ADAPT
    if not start < len(rows) <= 101 or 10**rows[-1]["LinSolRes"] >= target:
        return None
    keys = [k for k in rows[0] if k.startswith("rms[")]
    if len(keys) != 5 or any(row["Min CFL"] != row["Max CFL"] for row in rows):
        return None
    values = [sum(row[k] for k in keys) / len(keys) for row in rows]
    delta = [b - a for a, b in zip(values, values[1:])]
    if delta[0] > 10:
        delta[0] = 0
    # CSolver stores the newest change in the first slot on wraparound.
    series = delta[-1:] + delta[:-1]
    change = sum(series)
    flips = sum((a > 0) != (b > 0) for a, b in zip(series, series[1:]))
    if change > 2:
        return lower
    factor = decrease if flips > len(series) // 4 and change > -0.5 else increase
    return min(upper, max(lower, rows[-2]["Min CFL"] * factor))


def verify(ref, actual, ilu_tolerance=None):
    for i, (a, b) in enumerate(zip(ref, actual)):
        if a.keys() != b.keys():
            raise RuntimeError("Inconsistent history fields")
        for key, x in a.items():
            y = b[key]
            if ilu_tolerance and ("Linear_Solver" in key or "LinSol" in key):
                # Block-Jacobi partitions and coloring change the number of iterations.
                if not math.isfinite(y) or ("LinSolRes" in key and 10**y > ilu_tolerance):
                    raise RuntimeError(f"Iteration {i}, ILU solve missed tolerance: {key} = {y}")
                continue
            if key.startswith("rms[") or "LinSolRes" in key:
                x, y = 10**x, 10**y
            if not (math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-10)):
                # The last CFL is for the next, unmeasured step. Require both decisions
                # to follow the CPU policy on their own residuals, and report the split.
                if (ilu_tolerance and i + 1 == len(ref) and key in ("Min CFL", "Max CFL", "Avg CFL")
                        and all(predicted is not None and math.isclose(v, predicted, rel_tol=1e-8)
                                for v, predicted in ((x, terminal_cfl(ref)), (y, terminal_cfl(actual))))):
                    print(f"WARNING: next-step {key} differs after {i+1} steps: CPU {x}, GPU {y}")
                    continue
                raise RuntimeError(f"Iteration {i}, {key} mismatch {x} versus {y}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, default=[1, 2],
                        help="GPU counts to test, e.g. 1 2 4")
    parser.add_argument("--partition", choices=["GRAPH", "LINEAR"], default="GRAPH")
    parser.add_argument("--baseline", type=Path, help="also time a prior two-GPU implementation")
    parser.add_argument("--model", choices=["euler", "rans_sst"], default="euler")
    parser.add_argument("--flux", choices=("ROE", "AUSM", "AUSMPLUSUP", "HLLC", "SW", "MSW", "JST", "JST_KE"),
                        default="ROE")
    parser.add_argument("--reconstruction", choices=("GREEN_GAUSS", "LEAST_SQUARES", "WEIGHTED_LEAST_SQUARES"),
                        help="Enable flow MUSCL with this reconstruction gradient")
    parser.add_argument("--mesh", nargs=3, type=int, default=[65, 49, 33])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--adaptive", choices=["JACOBI", "ILU"],
                        help="use the adaptive CFL and restarted FGMRES benchmark preset for this preconditioner")
    parser.add_argument("--rho-drop", type=float, help="also report time to reduce log10(RMS density) by this amount")
    args = parser.parse_args()
    if args.rho_drop is not None and not (math.isfinite(args.rho_drop) and args.rho_drop > 0):
        parser.error("--rho-drop must be positive and finite")
    if min(args.steps, args.repeat, args.threads) < 1:
        parser.error("steps, repeat and threads must be positive")
    if min(args.mesh) < 2 or min(args.gpus) < 1 or max(args.gpus) > min(64, math.prod(args.mesh)):
        parser.error("invalid box size or device count")
    if len(set(args.gpus)) != len(args.gpus) or 1 not in args.gpus:
        parser.error("provide distinct GPU counts including 1 for the efficiency baseline")
    os.environ["SU2_CUDA_PARTITION"] = args.partition
    cfg = options(args.model + "_box")
    cfg["CONV_NUM_METHOD_FLOW"] = args.flux
    if args.flux in ("JST", "JST_KE"):
        if args.reconstruction:
            parser.error("centered fluxes do not use flow MUSCL")
        cfg["MUSCL_FLOW"] = "NO"
    if args.reconstruction:
        cfg.update(MUSCL_FLOW="YES", NUM_METHOD_GRAD_RECON=args.reconstruction,
                   SLOPE_LIMITER_FLOW="VENKATAKRISHNAN")
    cfg.update(ITER=args.steps, MESH_BOX_SIZE=tuple(args.mesh), LINEAR_SOLVER_ITER=8, OUTPUT_PRECISION=15,
               HISTORY_OUTPUT="(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,LINSOL)", OUTPUT_FILES="(NONE)")
    if args.adaptive:
        cfg.update(CFL_NUMBER=0.8, CFL_ADAPT="YES", CFL_ADAPT_PARAM="(0.5,1.15,0.2,3,0.05,2)",
                   LINEAR_SOLVER="RESTARTED_FGMRES", LINEAR_SOLVER_RESTART_FREQUENCY=4,
                   LINEAR_SOLVER_PREC=args.adaptive, LINEAR_SOLVER_ERROR="1e-8",
                   HISTORY_OUTPUT="(ITER,FLOW_ITER_TIME,RMS_RES,AERO_COEFF,LINSOL,CFL_NUMBER)")
        if args.adaptive == "ILU":
            cfg.update(CFL_NUMBER=0.4, CFL_ADAPT_PARAM=ILU_ADAPT,
                       LINEAR_SOLVER_ITER=16, LINEAR_SOLVER_ERROR="1e-11")
    exe = args.solver.resolve()
    cases = [("cpu", exe, 0)] + [(f"gpu{n}", exe, n) for n in args.gpus]
    if args.baseline:
        cases.append(("old2", args.baseline.resolve(), 2))
    results = {label: [] for label, _, _ in cases}
    drop_results = []
    ref = None
    for r in range(args.repeat):
        for label, binary, count in cases[::1 if r % 2 == 0 else -1]:
            elapsed = []
            duration, rows = measure(args.directory / f"{r+1}-{label}", binary, cfg, count, args.threads, elapsed)
            print(f"{label} {r+1} {duration:.8f} s", flush=True)
            if ref is None:
                ref = rows
            verify(ref, rows, float(cfg["LINEAR_SOLVER_ERROR"]) if args.adaptive == "ILU" else None)
            if args.rho_drop is not None:
                target = ref[0]["rms[Rho]"] - args.rho_drop
                step = next((i for i, row in enumerate(rows, 1) if row["rms[Rho]"] <= target), None)
                drop_results.append([label, r+1, target, step, sum(elapsed[:step]) if step else None])
            results[label].append(duration)
    if drop_results:
        with (args.directory / "time_to_drop.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", "repeat", "target_log10_rho", "steps", "seconds"])
            writer.writerows(drop_results)
        if any(row[-1] is None for row in drop_results):
            print("Some runs did not reach the requested density residual. See time_to_drop.csv.")
    times = {label: median(runs) for label, runs in results.items()}
    print(f"{args.model}, {args.flux}, {math.prod(args.mesh)} nodes, {args.steps} steps, {args.threads} threads")
    print("Median seconds", times)
    with (args.directory / "scaling.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "points", "steps", "threads", "gpus", "partition_policy",
                         "cpu_s", "gpu_s", "cpu_speedup", "gpu_speedup", "efficiency_pct",
                         "flux", "muscl_flow", "reconstruction"])
        for n in args.gpus:
            seconds = times[f"gpu{n}"]
            cpu, speedup = times["cpu"] / seconds, times["gpu1"] / seconds
            efficiency = 100 * speedup / n
            writer.writerow([args.model, math.prod(args.mesh), args.steps, args.threads, n, args.partition,
                             times["cpu"], seconds, cpu, speedup, efficiency, args.flux, cfg["MUSCL_FLOW"],
                             cfg.get("NUM_METHOD_GRAD_RECON", cfg.get("NUM_METHOD_GRAD", "DEFAULT"))])
            print(f"{n} GPU(s)  CPU speedup {cpu:.3f}x  GPU speedup {speedup:.3f}x  efficiency {efficiency:.2f}%")
    if "old2" in times and "gpu2" in times:
        print(f"old2/gpu2 {times['old2']/times['gpu2']:.3f}x")


if __name__ == "__main__":
    main()
