#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Check same-card NEMO FGMRES reproducibility and time complete solver iterations."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess

from wedge_regression import RefinedWedge, gpu_target, require, run_checks


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_run(case, path, pci, mode, diagnose):
    text = (path / "solver.log").read_text()
    identity = re.findall(r"\[CUDA_NEMO\] PCI=(\S+) AIR-5 reacting nodes=(\d+)", text)
    require("Exit Success" in text and [(p.lower(), int(n)) for p, n in identity] == [(pci, len(case.xy))]
            and f"FP64 AUSM implicit {case.dim}D" in text and "FGMRES LU_SGS LEVEL" in text,
            f"Wrong device or solve in {path}")
    header = next(line for line in text.splitlines() if "[CUDA_NEMO] FGMRES" in line)
    actual = re.search(r"\breduction=(\w+)", header)
    expected = "DETERMINISTIC" if mode == "SERIAL" else mode
    require("true_residual=YES" in header and (actual.group(1) if actual else "BEFORE") == expected,
            f"Wrong reduction in {path}")
    with (path / "history.csv").open() as f:
        keys, *rows = csv.reader(f, skipinitialspace=True)
    keys = [s.strip() for s in keys]
    require(len(rows) == case.steps and len(set(keys)) == len(keys)
            and all(len(row) == len(keys) and all(math.isfinite(float(x)) for x in row) for row in rows)
            and [int(row[keys.index("Inner_Iter")]) for row in rows] == list(range(case.steps)),
            f"Incomplete or invalid history in {path}")
    timing = keys.index("FlowIterTime(s)")
    dt = [float(row[timing]) for row in rows]
    require(min(dt) > 0, "Expected synchronized per-iteration wall times")
    # Preserve the actual decimal strings. Never compare rounded/transformed residuals.
    history = "\n".join(",".join(row[:timing] + row[timing+1:]) for row in [keys] + rows)
    raw = (path / "field.vtu").read_bytes()
    require(raw and raw == (path / f"field_{case.steps-1:06d}.vtu").read_bytes(), "Unexpected final field")
    diagnostics = [line for line in text.splitlines() if line.startswith(
        ("[CUDA_NEMO_SPACE]", "[CUDA_NEMO_LINEAR]", "[NEMO_POSITIVITY]"))]
    require(len(diagnostics) == (3 * case.steps if diagnose else 0), f"Unexpected diagnostics in {path}")
    info = dict(mode=mode, steps=case.steps, history=digest(history.encode()), field=digest(raw),
                mesh=digest((path / "mesh.su2").read_bytes()), config=digest((path / "run.cfg").read_bytes()))
    backend = re.search(r"\[CUDA_NEMO\] block_solve=(\w+)", text)
    if backend:
        info.update(block_solve=backend.group(1))
    if mode == "SERIAL":
        require(backend and backend.group(1) == "SERIAL", "Missing serial block solver")
    if diagnose:
        _, checks = run_checks(case, path, pci)
        info.update(diagnostics=digest("\n".join(diagnostics).encode()), checks=checks)
    else:
        info.update(iteration_seconds=math.fsum(dt), ms_per_step=1000 * math.fsum(dt) / case.steps)
    return info


def run(case, path, binary, device, pci, mode, diagnose, default=False, every_step=False, with_serial=False):
    case.write(path, case.steps, True)
    cfg = path / "run.cfg"
    cfg.write_text(re.sub(r"(?m)^(HISTORY_OUTPUT=.*)\)$", r"\1, FLOW_ITER_TIME)", cfg.read_text()))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, SU2_CUDA_GPUS="1", OMP_NUM_THREADS="1",
               SU2_CUDA_LU_SGS="LEVEL")
    env.pop("SU2_CUDA_FGMRES_REDUCTION", None)
    if not default and mode != "BEFORE":
        env["SU2_CUDA_FGMRES_REDUCTION"] = "DETERMINISTIC" if mode == "SERIAL" else mode
    if with_serial:
        env.pop("SU2_NEMO_BLOCK_SOLVE", None)
        if mode != "BEFORE" and not default:
            env["SU2_NEMO_BLOCK_SOLVE"] = "SERIAL" if mode == "SERIAL" else "COOPERATIVE"
    env.pop("SU2_NEMO_LINEAR_REPORT", None)
    env.pop("SU2_NEMO_OUTPUT_EVERY_STEP", None)
    if diagnose and every_step:
        env["SU2_NEMO_OUTPUT_EVERY_STEP"] = "1"
    if diagnose:
        env["SU2_NEMO_LINEAR_REPORT"] = "1"
    with (path / "solver.log").open("w") as f:
        subprocess.run([str(binary), "-t", "1", "run.cfg"], cwd=path, env=env, stdout=f,
                       stderr=subprocess.STDOUT, check=True, timeout=7200)
    result = inspect_run(case, path, pci, mode, diagnose)
    if with_serial and mode in ("ATOMIC", "DETERMINISTIC"):
        require(result.get("block_solve") == "COOPERATIVE", f"Expected cooperative block solver in {path}")
    print(path.name, result.get("iteration_seconds", "validation"), result["field"], flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--baseline", type=Path, help="Optional original executable instrumented with FLOW_ITER_TIME")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dim", type=int, choices=(2, 3), required=True)
    ap.add_argument("--nx", type=int, choices=(120, 240), default=120)
    ap.add_argument("--with-serial", action="store_true",
                    help="Also time the deterministic serial block solver and require identical cooperative output")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--every-step", action="store_true",
                    help="Compare every FP64 VTU byte in both untimed diagnostic runs. Uses several GiB per run.")
    ap.add_argument("--device", default=os.getenv("CUDA_VISIBLE_DEVICES"))
    ap.add_argument("--pci", default=os.getenv("SU2_NEMO_TEST_PCI"))
    args = ap.parse_args()
    require(args.repeats >= 2, "At least two runs are required")
    device, pci = gpu_target(args.device, args.pci)
    binary = args.binary.resolve()
    case = RefinedWedge(args.dim, args.nx, "gpu")
    case.output_every = case.steps
    args.out.mkdir(parents=True)
    runs = []
    modes = (("BEFORE",) if args.baseline else ()) + (("SERIAL",) if args.with_serial else ())
    modes += ("ATOMIC", "DETERMINISTIC")
    for i in range(args.repeats):
        for mode in modes[::(-1 if i % 2 else 1)]:
            exe = args.baseline.resolve() if mode == "BEFORE" else binary
            runs.append(run(case, args.out / f"{mode}_{i}", exe, device, pci, mode, False,
                            default=mode == "DETERMINISTIC" and i == 0, with_serial=args.with_serial))
    # Diagnostic text is deliberately disabled during timing.
    for i in range(2):
        runs.append(run(case, args.out / f"verify_{i}", binary, device, pci, "DETERMINISTIC", True,
                        every_step=args.every_step, with_serial=args.with_serial))
    fields = []
    if args.every_step:
        for step in range(case.steps):
            filename = f"field_{step:06d}.vtu"
            left, right = [(args.out / f"verify_{i}" / filename).read_bytes() for i in range(2)]
            require(left and left == right, f"First unequal or empty field at iteration {step} ({filename})")
            fields.append(digest(left))
        require(fields[-1] == runs[-1]["field"], "Unexpected final time slice")
        (args.out / "fields.sha256").write_text("".join(
            f"{value}  field_{step:06d}.vtu\n" for step, value in enumerate(fields)))
    fixed = [r for r in runs if r["mode"] in ("DETERMINISTIC", "SERIAL")]
    same = (all(len({r[key] for r in runs}) == 1 for key in ("mesh", "config"))
            and all(len({r[key] for r in fixed}) == 1 for key in ("history", "field"))
            and runs[-1]["diagnostics"] == runs[-2]["diagnostics"])
    times = {mode: median(r["iteration_seconds"] for r in runs
                          if r["mode"] == mode and "iteration_seconds" in r) for mode in modes}
    result = dict(binary=digest(binary.read_bytes()), device=device, pci=pci, runs=runs,
                  median_seconds=times, repeatable=same, matched_snapshots=len(fields),
                  baseline=digest(args.baseline.read_bytes()) if args.baseline else None)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    require(same, "Different fixed-order output; retain the individual runs for diagnosis")
    print("PASS", times)


if __name__ == "__main__":
    main()
