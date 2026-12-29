#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""CPU and CUDA AIR-5 positivity regression on the original zero-seed compression wedges."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from cuda_nemo_air5 import BUDGET, NAMES, check, external_flux, read_field
from cuda_nemo_steady import SteadyCase, assess, budget_geometry, budgets, read_history

PROFILES = {
    # steps, ramp length, last recomputed limiter index
    "direct": (500, 0, None),
    "gradual": (440, 45, 140),
    "ramp": (500, 4, 143),
}


class PositiveCase(SteadyCase):
    def __init__(self, name, profile, positive=True):
        super().__init__(name)
        self.steps, self.length, self.freeze = PROFILES[profile]
        self.start = 140 if self.length else 0
        self.positive = positive

    def write(self, path, steps, device):
        super().write(path, steps, device)
        if self.positive:
            with (path / "run.cfg").open("a") as f:
                f.write("NEMO_MUSCL_POSITIVITY= YES\n")


def solve(root, name, profile, lane, binary, device=None, pci=None):
    c = PositiveCase(name, profile, lane in ("cpu", "gpu"))
    folder = root / profile / name / lane
    c.run(folder, c.steps, binary, device, pci)
    h = read_history(folder)
    check(len(h["Inner_Iter"]) == c.steps, "Unexpected stopping point")
    print(folder, "drop", h["rms[Rho_0]"][0]-h["rms[Rho_0]"][-1], flush=True)


def limiter_statistics(folder, steps):
    log = (folder / "solver.log").read_text()
    counters = np.array(re.findall(r"\[NEMO_POSITIVITY\] limited=(\d+) invalid=(\d+) fallback=(\d+)", log), dtype=int)
    check(counters.shape == (steps, 3), f"Unexpected limiter report in {folder}")
    return dict(limited_last=int(counters[-1, 0]), limited_sum=int(counters[:, 0].sum()),
                invalid=int(counters[:, 1].sum()), fallback=int(counters[:, 2].sum()))


def compare_stock(c, root):
    """Compare methods only at equal iterations. The stock run need not have reached steady state."""
    ref = root / "stock"
    for file in ("run.cfg", "mesh.su2"):
        new = (root / "cpu" / file).read_text()
        check(new.replace("NEMO_MUSCL_POSITIVITY= YES\n", "") == (ref / file).read_text(),
              f"Non-matching stock {file}")
    log = (ref / "solver.log").read_text()
    check("NEMO_POSITIVITY" not in log and "CUDA_NEMO" not in log and "Exit Success" in log, "Wrong baseline")
    check("FGMRES is used" in log and "Using LU-SGS" in log, "Wrong CPU solver")
    cfg = (ref / "run.cfg").read_text()
    check(cfg.count("GAS_COMPOSITION= (0.77, 0.23, 0, 0, 0)") == 2, "Expected zero trace species")
    h = read_history(ref)
    r = h["rms[Rho_0]"]
    check(len(r) == c.steps, "Incorrect stock step count")
    count = re.findall(r"Warning: (\d+) reconstructed states for upwinding are non-physical", log)
    geom = budget_geometry(c)
    old = None
    defects = []
    for k in range(1, c.steps):
        stock = read_field(ref / f"field_{k:06d}.vtu", c)
        if old is not None:
            defects.append(abs(budgets(c, geom, old, stock)[1]))
        old = stock
    net = external_flux(c, geom[1], stock, geom[3])/geom[4]
    details = dict(drop=r[0]-r[-1], CD=h["CD"][-1], Cy=h["CL" if c.dim == 2 else "CSF"][-1],
                   max_defect=dict(zip(BUDGET, np.max(defects, axis=0))), net=dict(zip(BUDGET, net)),
                   fallback_last=int(count[-1]) if count else 0,
                   steady=bool(min(r[0]-r[-20:]) >= 6 and max(abs(net)) < 1.e-7))
    for lane in ("cpu", "gpu"):
        final = read_field(root / lane / f"field_{c.steps-1:06d}.vtu", c)
        rel = abs(final[:, 10:14]/stock[:, 10:14]-1)
        details["vs_"+lane] = dict(max_rel=dict(zip(NAMES[10:14], rel.max(axis=0))),
                                  rms_rel_P=np.sqrt(np.mean(rel[:, 1]**2)),
                                  abs_Y=abs(final[:, 18:]-stock[:, 18:]).max())
    return details


def evaluate(root, name, profile):
    c = PositiveCase(name, profile)
    folder = root / profile / name
    d = assess(c, folder, c.steps)
    d["stock"] = compare_stock(c, folder)
    for side in ("cpu", "gpu"):
        d[side]["species"] = limiter_statistics(folder / side, c.steps)
    d["positivity"] = bool(d["clipped_steps"] == 0 and all(
        x["limited_sum"] > 0 and x["invalid"] == 0 and x["fallback"] == 0
        for x in (d["cpu"]["species"], d["gpu"]["species"])))
    (folder / "validation.json").write_text(json.dumps(d, indent=2, allow_nan=False)+"\n")
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for key in ("cpu", "gpu", "stock"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--device", help="single physical GPU UUID")
    parser.add_argument("--pci", help="expected CUDA PCI bus ID")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["gradual"])
    parser.add_argument("--cases", nargs="+", choices=["wedge", "wedge3d"], default=["wedge", "wedge3d"])
    parser.add_argument("--analyze", action="store_true", help="read completed output directories")
    parser.add_argument("--diagnostic", action="store_true", help="report field and steady failures without aborting")
    args = parser.parse_args()
    if not args.analyze:
        check(args.stock and args.cpu and args.gpu and args.pci and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.device or ""),
              "Require --stock --cpu --gpu --device --pci")
    failures = []
    for profile in args.profiles:
        for name in args.cases:
            if not args.analyze:
                solve(args.out, name, profile, "stock", args.stock)
                solve(args.out, name, profile, "cpu", args.cpu)
                solve(args.out, name, profile, "gpu", args.gpu, args.device, args.pci)
            d = evaluate(args.out, name, profile)
            if not d["positivity"] or (not args.diagnostic and not (d["steady"] and d["consistent"])):
                failures.append(f"{profile}/{name}: see validation.json")
    check(not failures, "\n".join(failures))


if __name__ == "__main__":
    main()
