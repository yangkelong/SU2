#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Run fresh AIR-5 wedge cases against a freshly verified, independent fitted front."""
import argparse
import csv
import filecmp
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_nemo_air5 import BUDGET, geometry, read_field
from cuda_nemo_grid import RefinedWedge
from cuda_nemo_grid_analysis import steady_net
from cuda_nemo_positive import limiter_statistics
from cuda_nemo_steady import diagnostics, read_history
from reference.verify import STATIONS, generate, require
from wedge_metrics import compare, measure


def gpu_target(device, pci):
    """Never let a CUDA test silently use the default GPU or a list of devices."""
    require(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", device or ""),
            "Set CUDA_VISIBLE_DEVICES or --device to a single full GPU UUID")
    return device, pci_id(pci)


def pci_id(pci):
    require(re.fullmatch(r"(?:0000)?[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", (pci or "").lower()),
            "Set SU2_NEMO_TEST_PCI or --pci to the device's PCI bus ID")
    return pci[-12:].lower()


def check_archive(case, folder):
    """Recreate the prescribed inputs without modifying the archived CFD run."""
    with tempfile.TemporaryDirectory() as temp:
        expected = Path(temp)/"input"
        case.write(expected, case.steps, case.lane == "gpu")
        for name in ("mesh.su2", "run.cfg"):
            require(filecmp.cmp(expected/name, folder/name, shallow=False),
                    f"{folder/name} differs from the prescribed regression input")


def same_inputs(cpu, gpu):
    require(filecmp.cmp(cpu/"mesh.su2", gpu/"mesh.su2", shallow=False), "CPU and GPU meshes differ")
    cfg = (gpu/"run.cfg").read_text()
    flags = "ENABLE_CUDA= YES\nCUDA_FLOW= YES\n"
    require(cfg.count(flags) == 1 and cfg.replace(flags, "") == (cpu/"run.cfg").read_text(),
            "CPU and GPU configurations differ")


def run_checks(case, folder, pci=None):
    """Refuse incomplete solves, the wrong backend, and a wrong or unconverged physical problem."""
    cfg = (folder/"run.cfg").read_text().splitlines()
    for line in ("GAS_MODEL= AIR-5", "GAS_COMPOSITION= (0.77, 0.23, 0, 0, 0)",
                 "INLET_GAS_COMPOSITION= (0.77, 0.23, 0, 0, 0)", "FROZEN_MIXTURE= NO",
                 "VT_RESIDUAL_LIMITING= NO", "NEMO_MUSCL_POSITIVITY= YES", "MUSCL_FLOW= YES",
                 "CFL_ADAPT= NO", "LINEAR_SOLVER_ERROR= 1E-10", f"ITER= {case.steps}"):
        require(cfg.count(line) == 1, f"Missing or duplicated setting {line} in {folder}")
    settings = [line for line in cfg if line.startswith("NEMO_LIMITER_REGULARIZATION")]
    require(settings == (["NEMO_LIMITER_REGULARIZATION= YES"] if case.regularize_limiter else []),
            f"Wrong NEMO limiter variant in {folder}")
    log = (folder/"solver.log").read_text()
    require("Exit Success" in log, f"Incomplete solve in {folder}")
    h = read_history(folder)
    rms = h["rms[Rho_0]"]
    require(len(rms) == case.steps, f"Incomplete history in {folder}")
    require(all((h[k] == case.cfl).all() for k in ("Min CFL", "Max CFL")), "CFL changed")
    linear = h["Linear_Solver_Iterations"]
    require(linear.min() > 0 and linear.max() <= case.budget and h["LinSolRes"].max() <= -10.,
            f"Linear budget or estimated residual failed in {folder}")
    stats = limiter_statistics(folder, case.steps)
    require(stats["limited_sum"] > 0 and stats["invalid"] == stats["fallback"] == 0, f"Invalid limiter {stats}")
    stats.update(min_drop_last20=float(rms[0]-max(rms[-20:])), max_inner=int(linear.max()))
    if pci:
        devices = re.findall(r"\[CUDA_NEMO\] PCI=(\S+) AIR-5 reacting nodes=(\d+)", log)
        require([(p.lower(), int(n)) for p, n in devices] == [(pci, len(case.xy))]
                and f"FP64 AUSM implicit {case.dim}D" in log and "true_residual=YES" in log,
                f"Incorrect GPU backend, expected {pci}, got {devices}")
        space, lin = diagnostics(folder, case, case.steps)
        require(np.all(np.isfinite(space)) and space[-1, 2] > 0 and not space[:, 3].any(),
                "MUSCL reconstruction inactive or fell back")
        require(np.array_equal(linear, lin[:, 0]) and (lin[:, 2] >= 0).all() and lin[:, 2].max() <= 1.e-10
                and not lin[:, 4].any(), "GPU true residual, iterations or clipped update failed")
        stats.update(pci=pci, max_true=float(lin[:, 2].max()))
    else:
        require("[CUDA_NEMO]" not in log and "FGMRES is used" in log and "Using LU-SGS" in log,
                f"Incorrect CPU backend in {folder}")
    require(stats["min_drop_last20"] >= 6, f"Nonsteady final 20 steps in {folder}: {stats['min_drop_last20']}")
    final = folder/f"field_{case.steps-1:06d}.vtu"
    require(filecmp.cmp(final, folder/"field.vtu", shallow=False), f"Unexpected final field in {folder}")
    field = read_field(final, case)
    net = steady_net(case, geometry(case)[1], field)
    require(np.max(np.abs(net)) < 1.e-7, f"Steady boundary flux imbalance in {folder}: {net}")
    stats["normalized_net"] = dict(zip(BUDGET, map(float, net)))
    return field, stats


def paired(cpu, gpu):
    """Compare final fields in mesh order, avoiding relative errors on zero species and velocities."""
    return {
        "pressure_rel": (float(np.max(abs(gpu[:, 11]/cpu[:, 11]-1))), 1.e-7),
        "thermal_rel": (float(np.max(abs(gpu[:, 8:14]/cpu[:, 8:14]-1))), 1.e-7),
        "velocity_abs_m_s": (float(np.max(abs(gpu[:, 14:17]-cpu[:, 14:17]))), 1.e-4),
        "mass_fraction_abs": (float(np.max(abs(gpu[:, 18:]-cpu[:, 18:]))), 1.e-8),
    }


def report(root, cases, folders, truth, pci):
    fields, failures, records = {}, [], {}
    if len(cases) == 2:
        same_inputs(folders["cpu"], folders["gpu"])
    for lane, case in cases.items():
        field, stats = run_checks(case, folders[lane], pci if lane == "gpu" else None)
        fields[lane] = field
        m = measure(case, field)
        checks = compare(m, truth, case.nx)
        records[lane] = dict(folder=os.path.relpath(folders[lane], root), dim=case.dim,
                             nx=case.nx, ny=case.ny, nz=case.nz,
                             steps=case.steps, cells=len(case.cells), points=len(case.xy),
                             regularized_limiter=case.regularize_limiter,
                             solver=stats, measured=m, checks=checks)
        with (root/f"{lane}_stations.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x_mm", "reference_mm", "y35_mm", "error_mm", "error_cells", "area_mm"])
            for i, x in enumerate(STATIONS):
                y = m["y_mm"][i]
                dy = y-truth["y_mm"][i]
                writer.writerow([x, truth["y_mm"][i], y, dy, dy/m["spacing_mm"][i],
                                 m["area_mm"][i] if "area_mm" in m else ""])
        for name, q in checks.items():
            if not q["passed"]:
                failures.append(f"{lane} {name}: {q['value']:.9g} vs {q['reference']:.9g}, "
                                f"{q['kind']} error {q['error']:.4g} > {q['limit']:.4g}")
        print(f"{lane} fit {m['beta_fit_deg']:.6f} deg, local {m['beta_local_deg']:.6f} deg, "
              f"y42 {m['y42_mm']:.6f} mm, p2 {m['p2_Pa']:.4f} Pa, RH {m['jump_Pa']:.4f} Pa, "
              f"max offset {checks['max_error_cells']['value']:.4f} cells", flush=True)
    if len(fields) == 2:
        errors = paired(fields["cpu"], fields["gpu"])
        records["cpu_gpu"] = {}
        for name, (value, limit) in errors.items():
            records["cpu_gpu"][name] = dict(error=value, limit=limit, passed=value <= limit)
            if not value <= limit:
                failures.append(f"CPU/GPU {name}: {value:.4g} > {limit:.4g}")
        print("Max CPU/GPU errors", {k: v[0] for k, v in errors.items()}, flush=True)
    records["passed"] = not failures
    (root/"report.json").write_text(json.dumps(records, indent=2, allow_nan=False)+"\n")
    require(not failures, "\n".join(failures))
    print(f"PASS {', '.join(cases)} vs independent AIR-5 wedge. Results in {root}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True, help="Standalone C++ wedge reference binary")
    ap.add_argument("--recheck", action="store_true",
                    help="Regenerate the reference and verify archived solver folders without running SU2")
    ap.add_argument("--cpu", type=Path, help="CPU SU2_CFD or its output directory with --recheck")
    ap.add_argument("--gpu", type=Path, help="CUDA SU2_CFD or its output directory with --recheck")
    ap.add_argument("--device", default=os.getenv("CUDA_VISIBLE_DEVICES"))
    ap.add_argument("--pci", default=os.getenv("SU2_NEMO_TEST_PCI"))
    ap.add_argument("--dim", type=int, choices=(2, 3), required=True)
    ap.add_argument("--nx", type=int, choices=(120, 240), default=120)
    ap.add_argument("--regularize-limiter", action="store_true",
                    help="Enable scale regularization of weak primitive slopes on every selected backend")
    ap.add_argument("--timeout", type=int, default=7200, help="Seconds per solver process")
    dest = ap.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path, help="New output directory")
    dest.add_argument("--archive-root", type=Path, help="Create a unique run here (Meson)")
    args = ap.parse_args()
    if not (args.cpu or args.gpu):
        ap.error("Specify --cpu and/or --gpu")
    device, pci = None, None
    if args.gpu:
        if args.recheck:
            pci = pci_id(args.pci)
        else:
            device, pci = gpu_target(args.device, args.pci)
    if args.out:
        root = args.out.resolve()
        root.mkdir(parents=True)
    else:
        args.archive_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=f"{args.dim}d_{args.nx}_", dir=args.archive_root)).resolve()
    print(f"Wedge run: {root}", flush=True)
    truth = generate(args.reference, root/"reference")
    inputs = {k: p.resolve() for k, p in (("cpu", args.cpu), ("gpu", args.gpu)) if p is not None}
    cases = {k: RefinedWedge(args.dim, args.nx, k, regularize_limiter=args.regularize_limiter) for k in inputs}
    for case in cases.values():
        case.output_every = case.steps
    if args.recheck:
        folders = inputs
        for lane, case in cases.items():
            check_archive(case, folders[lane])
    else:
        folders = {k: root/k for k in cases}
        # CPU children have no visible GPU. There is at most one CUDA solve in this test.
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = []
            for lane, case in cases.items():
                target = (device, pci) if lane == "gpu" else (None, None)
                tasks.append(pool.submit(case.execute, folders[lane], inputs[lane], *target, timeout=args.timeout))
            for task in tasks:
                task.result()
    report(root, cases, folders, truth, pci)


if __name__ == "__main__":
    main()
