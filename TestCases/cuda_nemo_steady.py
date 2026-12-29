#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Steady reacting AIR-5 with a local pseudo-time step and MUSCL on the P2 compression ramps."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import numpy as np

from cuda_nemo_air5 import Case, check, conserved, geometry, external_flux, gas, read_field, NAMES, BUDGET
from cuda_nemo_implicit import ImplicitCase, projected_flux


class SteadyCase(ImplicitCase):
    def __init__(self, name, cfl=2., gradient="GREEN_GAUSS", limiter="VENKATAKRISHNAN", budget=25):
        super().__init__(name)
        self.cfl, self.gradient, self.limiter, self.budget = cfl, gradient, limiter, budget

    kappa, freeze, seed, order, output_every = 0., None, 0., 2, 1

    start, length, venkat = 0, 0, .05

    def write(self, path, steps, device):
        super().write(path, steps, device)
        file = path / "run.cfg"
        cfg = file.read_text()
        cfg = re.sub(r"TIME_DOMAIN=.*?UNST_CFL_NUMBER= 0", f"""TIME_DOMAIN= NO
ITER= {steps}
CFL_NUMBER= {self.cfl}
CFL_ADAPT= NO""", cfg, flags=re.S)
        cfg = cfg.replace("MUSCL_FLOW= NO", f"""MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= {self.limiter}
VENKAT_LIMITER_COEFF= {self.venkat}
MUSCL_KAPPA_FLOW= {self.kappa}""")
        cfg = cfg.replace("GREEN_GAUSS", self.gradient).replace("LINSOL, LIFT", "LINSOL, CFL_NUMBER, LIFT")
        cfg = cfg.replace("HISTORY_WRT_FREQ_TIME", "HISTORY_WRT_FREQ_INNER")
        cfg = cfg.replace("SCREEN_WRT_FREQ_TIME", "SCREEN_WRT_FREQ_INNER")
        cfg = cfg.replace("OUTPUT_WRT_FREQ= 1\n", f"OUTPUT_WRT_FREQ= {self.output_every}\nWRT_VOLUME_OVERWRITE= NO\n")
        if self.freeze is not None:
            cfg += f"LIMITER_ITER= {self.freeze}\n"
        if self.length:
            cfg += f"RAMP_MUSCL= YES\nRAMP_MUSCL_COEFF= ({self.start}, 1, {self.length})\n"
        if self.seed:
            s = self.seed
            cfg = cfg.replace("0.77, 0.23, 0, 0, 0", f"{.77-3*s}, 0.23, {s}, {s}, {s}")
        if self.order == 1:
            cfg = cfg.replace("MUSCL_FLOW= YES", "MUSCL_FLOW= NO")
        file.write_text(cfg)

    def run(self, path, steps, exe, device=None, pci=None):
        self.write(path, steps, device)
        cmd = [str(exe.resolve())] + (["-t", "1"] if device else []) + ["run.cfg"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "", OMP_NUM_THREADS="1", SU2_CUDA_GPUS="1",
                   SU2_NEMO_LINEAR_REPORT="1", SU2_CUDA_LU_SGS="LEVEL")
        log = path / "solver.log"
        with log.open("w") as f:
            result = subprocess.run(cmd, cwd=path, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=1800)
        text = log.read_text()
        check(result.returncode == 0 and "Exit Success" in text, f"Solver failure in {log}")
        if device:
            check(f"[CUDA_NEMO] PCI={pci} AIR-5 reacting nodes={len(self.xy)}" in text and
                  f"FP64 AUSM implicit {self.dim}D" in text, f"Wrong backend in {log}")
        else:
            check("[CUDA_NEMO]" not in text, f"Invalid CPU baseline in {log}")


PROFILES = {"original": 500, "reference": 350, "rampzero": 440, "study1": 460, "fast1": 420, "short": 520,
            "transition": 460,
            "rampseed": 440, "rampseed2": 440, "control": 350}


def setup(name, profile):
    c = SteadyCase(name)
    if profile == "reference":
        c.order = 1
    if profile.startswith("ramp") or profile == "study1":
        c.start, c.length = 140, 45
        c.freeze = 160 if profile == "study1" else 140
    if profile == "fast1":
        c.start, c.length, c.freeze, c.seed = 140, 4, 144, 1.e-5
    if profile == "transition":
        c.start, c.length, c.freeze, c.seed = 140, 4, 143, 1.e-5
    if profile == "short":
        c.start, c.length, c.freeze, c.seed = 140, 2, 142, 1.e-5
    if profile == "control":
        c.freeze = 60
    if profile in ("study1", "rampseed", "rampseed2", "control"):
        c.seed = 1.e-5
    if profile == "rampseed2":
        c.gradient = "WEIGHTED_LEAST_SQUARES"
    return c


def exterior_states(case):
    """Independent state for the prescribed inlet speed and the Mach-4 top."""
    from cuda_nemo_air5 import WEDGE, CV, R, LEVELS
    p, t, tv, mach = WEDGE
    s = case.seed
    y = np.array([.77-3*s, .23, s, s, s])
    rho = p / (y @ R * t)
    levels = LEVELS + [
        (2817., [0., 54673.4576, 63171.396278024, 65994.503424456, 69061.2096, 70499.9848,
                 74910.5501756, 76288.75293968, 86761.88537552, 87144.31182368, 88860.77063728,
                 89817.55614528, 89884.45919208, 90427.02132, 90642.8376, 91117.633416],
         [4, 8, 2, 4, 4, 4, 4, 2, 4, 2, 4, 4, 2, 2, 2, 4]),
        (0., [0., 27664.6964558198, 41493.0931356021], [4, 10, 6]),
        (0., [0., 227.707757028, 326.5688785704, 22830.2863226224, 48619.9303643416], [5, 3, 1, 5, 1])]
    eve = 0.
    for i, (theta, temps, weights) in enumerate(levels):
        q = np.exp(-np.array(temps) / tv) * weights
        vib = theta / np.expm1(theta / tv) if theta else 0.
        eve += y[i] * R[i] * (vib + q @ temps / q.sum())
    ei = (y @ CV) * t + eve + y[2:] @ [3.e6, 3.36e7, 1.54e7]
    speed = mach * np.sqrt((1 + y @ R / (y @ CV)) * p / rho)
    return {tag: rho * np.r_[y, u, 0., 0., ei + .5*u*u, eve][None, :]
            for tag, u in (("inlet", 4401.568652679799), ("top", speed))}


def dual_edges(case):
    """Independent 2D median normals, integrated across each half layer for the extrusion."""
    base = Case("wedge")
    cells = base.cells
    points = base.xy[cells]
    delta = points.mean(axis=1, keepdims=True) - .5 * (points + np.roll(points, -1, axis=1))
    normal = np.column_stack((delta[:, :, 1].ravel(), -delta[:, :, 0].ravel(), np.zeros(cells.size)))
    pair = np.column_stack((cells.ravel(), np.roll(cells, -1, axis=1).ravel()))
    normal[pair[:, 0] > pair[:, 1]] *= -1
    pair, ids = np.unique(np.sort(pair, axis=1), axis=0, return_inverse=True)
    area = np.zeros((len(pair), 3))
    np.add.at(area, ids.ravel(), normal)
    if case.dim == 3:
        n = len(base.xy)
        k = np.arange(2*n)
        pair = np.vstack((pair, pair+n, pair+2*n, np.column_stack((k, k+n))))
        z = np.zeros((n, 3))
        z[:, 2] = geometry(base)[0]
        area = np.vstack((area*.0005, area*.001, area*.0005, z, z))
    return pair.T, area, np.linalg.norm(area, axis=1)


def local_dt(case, edges, volume, normals, u):
    (i, j), area, mag = edges
    _, vel, a = gas(u)
    radius = .5 * (abs(((vel[i]+vel[j])*area).sum(1)) + (a[i]+a[j])*mag)
    total = np.bincount(i, radius, len(u)) + np.bincount(j, radius, len(u))
    for tag in ("inlet", "top", "exit"):
        idx, n = normals[tag]
        total[idx] += abs((vel[idx] * n).sum(1)) + a[idx] * np.linalg.norm(n, axis=1)
    return case.cfl * volume / total


def read_history(folder):
    with (folder / "history.csv").open() as f:
        names = [s.strip().strip('"') for s in f.readline().split(",")]
        table = np.loadtxt(f, delimiter=",", ndmin=2)
    hist = dict(zip(names, table.T))
    check(np.isfinite(table).all() and np.array_equal(hist["Inner_Iter"], np.arange(len(table))),
          f"Invalid history {folder}")
    return hist


def diagnostics(folder, case, steps):
    text = (folder / "solver.log").read_text()
    check("FGMRES LU_SGS LEVEL" in text and f"local_CFL={case.cfl:g} MUSCL={'YES' if case.order==2 else 'NO'}" in text,
          "Incorrect steady backend")
    pattern = r"\[CUDA_NEMO_SPACE\] min_dt=(\S+) max_dt=(\S+) reconstructed=(\d+) fallback=(\d+)"
    space = np.array(re.findall(pattern, text), dtype=float)
    pattern = r"\[CUDA_NEMO_LINEAR\] it=(\d+) estimate=(\S+) true=(\S+) relaxed=(\d+) clipped=(\d+)"
    linear = np.array(re.findall(pattern, text), dtype=float)
    check(len(space) == len(linear) == steps and np.isfinite(linear).all() and
          (space[:, 0] > 0).all() and (space[:, 1] > space[:, 0]).all(), "Invalid space/linear records")
    return space, linear


def budgets(case, geom, old, new):
    volume, normals, edges, exterior, scale = geom
    dt = local_dt(case, edges, volume, normals, old)
    change = ((volume/dt)[:, None] * conserved(new-old)).sum(0)
    flux = external_flux(case, normals, old, exterior)
    correction = projected_flux(case, normals, old, new, exterior)
    return np.array([dt.min(), dt.max()]), (change + flux + correction)/scale, flux/scale


def budget_geometry(case):
    exterior = exterior_states(case)
    inlet = exterior["inlet"]
    p, velocity, _ = gas(inlet)
    speed = velocity[0, 0]
    scale = conserved(inlet)[0]
    scale[3:6] = scale[0] * speed
    scale[-1] += p[0]
    vol, normals = geometry(case)
    scale *= speed * abs(normals["inlet"][1][:, 0].sum())
    return vol, normals, dual_edges(case), exterior, scale


def assess(case, root, steps):
    folders = [root / s for s in ("cpu", "gpu")]
    for file in ("run.cfg", "mesh.su2"):
        texts = [(p / file).read_text() for p in folders]
        check(texts[0] == texts[1].replace("ENABLE_CUDA= YES\nCUDA_FLOW= YES\n", ""), f"Unequal {file}")
    hist = [read_history(p) for p in folders]
    space, linear = diagnostics(folders[1], case, steps)
    check(np.array_equal(hist[1]["Linear_Solver_Iterations"], linear[:, 0]), "Linear history mismatch")
    geom = budget_geometry(case)
    data = {}
    for side, h in zip(("cpu", "gpu"), hist):
        check(len(h["Inner_Iter"]) == steps and all(np.all(h[key] == case.cfl) for key in ("Min CFL", "Max CFL")),
              "Step count or CFL mismatch")
        r = h["rms[Rho_0]"]
        drop = r[0] - r
        hits = np.flatnonzero(np.convolve((drop >= 6).astype(int), np.ones(20), mode="valid") == 20)
        # A first-order startup may have reached the target before MUSCL was switched on.
        hits = hits[hits >= (case.start + case.length + 1 if case.length else 0)]
        data[side] = {"final_log_rho0": r[-1], "drop": drop[-1], "drop_last20_min": float(min(drop[-20:])),
                      "six_decades_20_steps_first": int(hits[0]+1) if len(hits) else None,
                      "linear_mean": h["Linear_Solver_Iterations"].mean(), "linear_max": h["Linear_Solver_Iterations"].max(),
                      "CD": h["CD"][-1], "Cy": h["CL" if case.dim == 2 else "CSF"][-1]}
    dr = abs(hist[0]["rms[Rho_0]"]-hist[1]["rms[Rho_0]"])
    diff = np.flatnonzero(dr > 1.e-5)
    data.update(first_log_gap_gt_1e_minus_5=int(diff[0]+1) if len(diff) else None,
                max_abs_log_gap=dr.max(), max_true=linear[:, 2].max(),
                linear_misses=int(sum(linear[:, 2] > 1.e-10)), relaxed_steps=int(sum(linear[:, 3] > 0)),
                clipped_steps=int(sum(linear[:, 4] > 0)), dt_last=space[-1, :2].tolist(),
                reconstructed_last=int(space[-1, 2]), fallback_last=int(space[-1, 3]))
    fields = [*NAMES[10:14], "rhoE", "rhoEve"]
    indices = [NAMES.index(s) for s in fields]
    rel, scaled, balance, times = [], [], [], []
    old = None
    with (root / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "cpu_log_rho0", "gpu_log_rho0", "true_linear", "relaxed", "clipped",
                         "min_dt", "max_dt", "reconstructed", "fallback", "dt_error"] +
                        ["rel_"+k for k in fields] + ["abs_Y", "abs_velocity"] +
                        [s+"_"+k for s in ("cpu_defect", "gpu_defect", "cpu_net", "gpu_net") for k in BUDGET])
        # SU2 starts writing indexed steady VTU files at Inner_Iter=1 (second update).
        for i in range(1, steps):
            new = [read_field(p / f"field_{i:06d}.vtu", case) for p in folders]
            a, b = new
            err = abs(a-b)
            rel.append((err[:, indices]/a[:, indices]).max(axis=0))
            scaled.append([err[:, 18:].max(), err[:, 14:17].max()])
            if old is not None:
                dt, defect, net = map(np.array, zip(*(budgets(case, geom, u, v) for u, v in zip(old, new))))
                times.append(abs(dt[1]/space[i, :2]-1).max())
                balance.append(abs(defect))
                row = [times[-1], *rel[-1], *scaled[-1], *defect.ravel(), *net.ravel()]
            else:
                row = ["", *rel[-1], *scaled[-1]] + [""]*28
            writer.writerow([i+1, *(h["rms[Rho_0]"][i] for h in hist), *linear[i, 2:], *space[i], *row])
            old = new
    data.update(final_rel=dict(zip(fields, rel[-1])), max_rel=dict(zip(fields, np.max(rel, 0))),
                final_abs_Y=scaled[-1][0], max_abs_Y=np.max(scaled, 0)[0],
                max_abs_velocity=np.max(scaled, 0)[1], dt_error=max(times))
    # Classification is based on GPU diagnostics only. All steps, including
    # clipping/relaxation, are retained for the principal comparison.
    clean = linear[2:, 3:].sum(1) == 0
    data["unmodified_gpu_steps_measured"] = int(clean.sum())
    for j, side in enumerate(("cpu", "gpu")):
        defect = np.array(balance)[:, j]
        net = external_flux(case, geom[1], old[j], geom[3])/geom[4]
        data[side].update(net=dict(zip(BUDGET, net)), max_defect=dict(zip(BUDGET, defect.max(axis=0))),
                          last_defect=dict(zip(BUDGET, defect[-1])))
        if j == 1 and clean.any():
            data[side]["max_unmodified_defect"] = dict(zip(BUDGET, defect[clean].max(axis=0)))
    data["discrete_balance"] = bool(np.max(balance) < 1.e-8)
    data["consistent"] = bool(np.max(rel) < 1.e-7 and data["max_abs_Y"] < 1.e-8 and
                              data["max_abs_velocity"] < 1.e-4)
    data["steady"] = bool(steps >= 20 and all(data[s]["drop_last20_min"] >= 6 and
                          max(map(abs, data[s]["net"].values())) < 1.e-7 for s in ("cpu", "gpu")))
    (root / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(root, "fields", data["consistent"], "steady", data["steady"], "dt", max(times),
          "max_rel", np.max(rel), "dlog", *(data[s]["drop"] for s in ("cpu", "gpu")),
          "defect", np.max(balance), "GPU net", max(map(abs, data["gpu"]["net"].values())), flush=True)
    check(max(times) < 1.e-10 and not data["linear_misses"], "Local time step or linear solve regression")
    check(data["discrete_balance"], "Pseudo-time conservation regression")
    if case.order == 2 and steps > case.start + case.length + 2:
        check(data["reconstructed_last"] > 0, "No active second-order reconstruction")
    return data


def perturbation_test(args, name, steps):
    class Perturbed(SteadyCase):
        def write(self, path, count, device):
            super().write(path, count, device)
            cfg = path / "run.cfg"
            cfg.write_text(cfg.read_text().replace("MACH_NUMBER= 4.0", f"MACH_NUMBER= {np.nextafter(4., 5.)}"))

    c = Perturbed(name)
    c.output_every = steps
    p = args.out / "perturb" / name / "cpu"
    if not args.analyze:
        c.run(p, steps, args.cpu)
    check("MACH_NUMBER= 4.000000000000001" in (p / "run.cfg").read_text(), "Missing perturbation")
    a = read_field(args.out / "original" / name / "cpu" / "field.vtu", c)
    b = read_field(p / "field.vtu", c)
    gap = (abs(a[:, 10:14]-b[:, 10:14])/a[:, 10:14]).max(0)
    (p / "sensitivity.json").write_text(json.dumps(dict(zip(NAMES[10:14], gap)), indent=2)+"\n")
    print(name, "CPU 1 ULP sensitivity", gap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cpu", "gpu"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", help="single physical GPU UUID")
    parser.add_argument("--pci", help="expected CUDA PCI bus ID")
    parser.add_argument("--analyze", action="store_true", help="use existing results")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["reference", "rampzero", "original"])
    parser.add_argument("--cases", nargs="+", choices=["wedge", "wedge3d"], default=["wedge", "wedge3d"])
    parser.add_argument("--perturb", action="store_true", help="rerun the original CPU with Mach 4 + 1 ULP")
    parser.add_argument("--strict", action="store_true", help="require field agreement and steady convergence on every run")
    args = parser.parse_args()
    if not args.analyze:
        check(args.cpu and args.gpu and args.pci and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.device or ""),
              "Require --cpu --gpu --pci --device")
    if args.perturb:
        check("original" in args.profiles, "--perturb requires the original profile")
    failures = []
    for profile in args.profiles:
        for name in args.cases:
            c = setup(name, profile)
            steps = 540 if (profile, name) == ("fast1", "wedge3d") else PROFILES[profile]
            folder = args.out / profile / name
            if not args.analyze:
                c.run(folder / "cpu", steps, args.cpu)
                c.run(folder / "gpu", steps, args.gpu, args.device, args.pci)
            d = assess(c, folder, steps)
            if profile == "original" and args.perturb:
                perturbation_test(args, name, steps)
            if (args.strict or profile in ("rampzero", "reference")) and not d["consistent"]:
                failures.append(str(folder)+" field mismatch")
            if (args.strict or profile == "reference") and not d["steady"]:
                failures.append(str(folder)+" not steady")
    check(not failures, "\n".join(failures))


if __name__ == "__main__":
    main()
