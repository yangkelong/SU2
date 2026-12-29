#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Implicit AIR-5. Compare native SU2 with the resident FGMRES / LU-SGS path."""
import argparse
import csv
import json
import os
from pathlib import Path
import re

import numpy as np

from cuda_nemo_air5 import (Case, check, conserved, history, gas, compare, validate, state, R, CV, WEDGE,
                           BUDGET, geometry, read_field)


class ImplicitCase(Case):
    scheme = "implicit"
    budget = 15

    def write(self, path, steps, device):
        super().write(path, steps, device)
        file = path / 'run.cfg'
        cfg = file.read_text().replace("EULER_EXPLICIT", f"""EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= LU_SGS
LINEAR_SOLVER_ERROR= 1E-10
LINEAR_SOLVER_ITER= {self.budget}""")
        if self.tube:
            cfg += "HISTORY_OUTPUT= (ITER, RMS_RES, LINSOL)\n"
        else:
            cfg = cfg.replace("RMS_RES, LIFT", "RMS_RES, LINSOL, LIFT")
        file.write_text(cfg)


def projected_flux(case, normals, old, new, exterior=None):
    """Boundary J_left(U_old) dU, projected on the seven conserved budgets.

    Reconstruct directional derivatives from independent VTU fields instead
    of reading the solver's residuals, matrix or linear increment.
    """
    u, du = old[:, :10], new[:, :10] - old[:, :10]
    q, dq = conserved(u), conserved(du)
    p, vel, a = gas(u)
    rho, drho = q[:, 0], dq[:, 0]
    cv = (u[:, :5] * CV).sum(1)
    dc = (du[:, :5] * CV).sum(1)
    r = (u[:, :5] * R).sum(1)
    dr = (du[:, :5] * R).sum(1)
    de = du[:, 8] - du[:, 9] - (du[:, 2:5] * [3.e6, 3.36e7, 1.54e7]).sum(1)
    de -= (vel * du[:, 5:8]).sum(1) - .5 * drho * (vel**2).sum(1)
    dp = dr * (p / r) + r / cv * (de - dc * (p / r))
    da = .5 * a * ((dr - r / cv * dc) / (cv + r) + dp / p - drho / rho)
    dv = (du[:, 5:8] - vel * drho[:, None]) / rho[:, None]
    q[:, -1] += p
    dq[:, -1] += dp
    flux = np.zeros(7)
    for tag, (idx, normal) in normals.items():
        if case.tube or tag in ("wall", "front", "back"):
            dm = (du[idx, 5:8] * normal).sum(1)
            df = q[idx] * (dm / rho[idx])[:, None]
            df[:, 3:6] += dp[idx, None] * normal
            flux += df.sum(0)
            continue
        area = np.linalg.norm(normal, axis=1)
        n = normal / area[:, None]
        ml = (vel[idx] * n).sum(1) / a[idx]
        dml = ((dv[idx] * n).sum(1) - ml * da[idx]) / a[idx]
        # SU2 holds the ghost state fixed in the Jacobian, even at the exit.
        ghost = u[idx] if tag == "exit" else (state(*WEDGE)[None, :] if exterior is None else exterior[tag])
        pr, vr, ar = gas(ghost)
        qr = conserved(ghost)
        qr[:, -1] += pr
        mr = (vr * n).sum(1) / ar
        sub = abs(ml) <= 1
        mf = np.where(sub, .25 * (ml+1)**2, np.maximum(ml, 0))
        mf += np.where(abs(mr) <= 1, -.25 * (mr-1)**2, np.minimum(mr, 0))
        dmf = np.where(sub, .5 * (ml+1) * dml, dml)
        dpf = np.where(sub, .25 * ((ml+1)**2 * (2-ml) * dp[idx]
                                  + 3 * (1-ml**2) * p[idx] * dml), dp[idx])
        upstream = np.where((mf >= 0)[:, None], q[idx] * a[idx, None], qr * ar[:, None])
        df = np.maximum(mf, 0)[:, None] * (dq[idx] * a[idx, None] + q[idx] * da[idx, None])
        df += upstream * np.where(mf >= -1, dmf, 0)[:, None]
        df[:, 3:6] += np.where(mf >= -1, dpf, 0)[:, None] * n
        flux += (df * area[:, None]).sum(0)
    return flux


def add_implicit_flux(case, normals, old, new, side, row, integral):
    correction = case.dt * projected_flux(case, normals, old, new)
    integral += correction
    for key, value in zip(BUDGET, correction):
        row[f"{side}_{key}_linearized_step"] = value


def linear_history(path):
    file, = path.glob("history*.csv")
    with file.open() as f:
        reader = csv.reader(f, skipinitialspace=True)
        names = [s.strip() for s in next(reader)]
        data = np.array(list(reader), dtype=float)
    return data[:, names.index("Linear_Solver_Iterations")], 10.**data[:, names.index("LinSolRes")]


def convergence(case, folder, steps, capped=False):
    cpu, gpu = folder / "cpu", folder / "gpu"
    text = (gpu / "solver.log").read_text()
    cpu_log = (cpu / "solver.log").read_text()
    check("Euler implicit method" in cpu_log and "FGMRES is used" in cpu_log and
          "Using LU-SGS preconditioning" in cpu_log, "Unexpected CPU linear backend")
    check(f"FGMRES LU_SGS LEVEL block={7+case.dim} " in text and
          f"max_iter={case.budget} true_residual=YES" in text, "Unexpected CUDA backend")
    pattern = r"\[CUDA_NEMO_LINEAR\] it=(\d+) estimate=(\S+) true=(\S+) relaxed=(\d+) clipped=(\d+)"
    diag = np.array(re.findall(pattern, text), dtype=float)
    check(diag.shape == (steps, 5) and np.isfinite(diag).all(), "Missing or invalid Krylov diagnostics")
    ci, cr = linear_history(cpu)
    gi, gr = linear_history(gpu)
    true = diag[:, 2]
    check(len(ci) == steps and np.array_equal(ci, gi) and np.array_equal(gi, diag[:, 0]),
          "Different iteration counts")
    check(np.allclose(gr, diag[:, 1], rtol=1.e-12, atol=0.), "GPU history disagrees with FGMRES")
    check(np.max(abs(true-gr)) < 2.e-14, "Unreliable Krylov residual estimate")
    check(not diag[:, 3:].any(), "Update limited or clipped, balance using delta U no longer applies")
    check(np.isfinite(cr).all() and np.min(ci) > 0, "Invalid CPU history")
    if capped:
        check(np.all(ci == 1) and np.all(true > 1.e-10) and np.all(cr > 1.e-10),
              "One-column test must exercise an unconverged preconditioned solve")
    else:
        check(max(true.max(), cr.max(), gr.max()) < 1.e-10, "Linear tolerance not met")
    hc, _ = history(cpu, case, steps)
    hg, _ = history(gpu, case, steps)
    columns = dict(step=np.arange(1, steps+1), cpu_it=ci, gpu_it=gi, cpu_est=cr, gpu_est=gr, gpu_true=true,
                   relaxed=diag[:, 3], clipped=diag[:, 4])
    for key in hc:
        columns["cpu_" + key] = hc[key]
        columns["gpu_" + key] = hg[key]
    np.savetxt(folder / "convergence.csv", np.column_stack(list(columns.values())), delimiter=",",
               header=",".join(columns), comments="")
    return dict(iterations={str(int(i)): int(np.sum(ci == i)) for i in np.unique(ci)},
                max_true=float(true.max()), max_cpu_estimate=float(cr.max()), max_gpu_estimate=float(gr.max()),
                max_estimate_gap=float(abs(gr-cr).max()), max_true_gap=float(abs(gr-true).max()),
                max_width=int(re.search(r"max_width=(\d+)", text).group(1)),
                outer={k: dict(first=float(v[0]), peak=float(v.max()), last=float(v[-1]),
                               drop_from_peak=float(np.log10(v.max()/v[-1]))) for k, v in hc.items()})


def balance_details(case, folder, result):
    # Preserve the uncorrected budget too. An old-state boundary flux alone
    # does not describe linearly implicit Euler, even with an exact solve.
    trace = np.genfromtxt(folder / "trace.csv", delimiter=",", names=True, dtype=np.longdouble)
    trace = np.atleast_1d(trace)
    initial = result["initial"]
    momentum = initial["mass"] * max(np.max(gas(case.u0)[2]), np.max(abs(gas(case.u0)[1])))
    for side in ("cpu", "gpu"):
        raw, changes = {}, {}
        for key in BUDGET:
            tag = side + "_" + key
            scale = momentum if key.startswith("mom_") else initial[key]
            delta = trace[tag] - initial[key]
            flux = trace[tag + "_net_out"] - trace[tag + "_linearized_step"].cumsum()
            raw[key] = float(np.max(abs(delta + flux)) / scale)
            changes[key] = float(np.max(abs(delta)) / scale)
        result.setdefault("old_flux_only", {})[side] = raw
        result.setdefault("total_change", {})[side] = changes


def verify(case, folder, steps):
    cpu, gpu = folder / "cpu", folder / "gpu"
    for file in ["mesh.su2"] + (["initial_00000.csv"] if case.tube else []):
        check((cpu / file).read_bytes() == (gpu / file).read_bytes(), f"Input mismatch {file}")
    backend = "ENABLE_CUDA= YES\nCUDA_FLOW= YES\n"
    cfg = (gpu / "run.cfg").read_text()
    check(backend in cfg and cfg.replace(backend, "", 1) == (cpu / "run.cfg").read_text(),
          "CPU/GPU configuration mismatch")
    linear = convergence(case, folder, steps)
    result = compare(case, cpu, gpu, steps, folder, add_implicit_flux)
    result["linear"] = linear
    balance_details(case, folder, result)
    validate(result)
    if case.tube:
        for side in ("cpu", "gpu"):
            for key in ("mass", "nitrogen", "oxygen", "energy"):
                check(result["total_change"][side][key] < 1.e-10, "Closed tube inventory drift")
    return result


def run_pair(args, case, folder, steps):
    case.run(folder / "cpu", steps, args.cpu)
    case.run(folder / "gpu", steps, args.gpu, args.device, args.pci)


def check_preconditioner(args, case, folder):
    # Compare the first preconditioned direction, scaled by one Arnoldi
    # coefficient. A fully converged solve could hide a wrong ordering.
    case.budget = 1
    run_pair(args, case, folder, 1)
    linear = convergence(case, folder, 1, capped=True)
    u, v = (read_field(folder / s / f"field_{case.first:05d}.vtu", case) for s in ("cpu", "gpu"))
    scale = np.maximum(abs(u[:, :10] - case.u0).max(0), 1.e-6)
    error = np.max(abs(u[:, :10] - v[:, :10]).max(0) / scale)
    check(error < 1.e-7 and linear["max_estimate_gap"] < 1.e-12, "Preconditioned increment mismatch")
    return dict(increment_error=float(error), **linear)


def temporal_order(name, paths, coarse):
    case = ImplicitCase(name)
    vol, _ = geometry(case)
    fields = [10, 11, 12, 13, 8, 9]
    result = {}
    for side in ("cpu", "gpu"):
        u, v, w = [read_field(path / side / f"field_{level * coarse + case.first - 1:05d}.vtu", case)[:, fields]
                   for path, level in zip(paths, (1, 2, 4))]
        scale = (vol[:, None] * abs(w)).sum(0)
        d0 = (vol[:, None] * abs(u - v)).sum(0) / scale
        d1 = (vol[:, None] * abs(v - w)).sum(0) / scale
        check(np.all((d1 > 0) & (d1 < d0)), "No improvement with time refinement")
        result[side] = {key: dict(coarse=float(a), fine=float(b), order=float(np.log2(a / b)))
                        for key, a, b in zip(("rho", "p", "T", "Tve", "rhoE", "rhoEve"), d0, d1)}
    return result


def refine(args, name, folder):
    # Physical end time is 50 coarse steps. Keep the mesh unchanged.
    paths = [folder]
    for level in (2, 4):
        case = ImplicitCase(name)
        case.dt /= level
        path = folder / f"refined-{level}"
        paths.append(path)
        run_pair(args, case, path, 50 * level)
        result = verify(case, path, 50 * level)
        (path / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return temporal_order(name, paths, 50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "gpu", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", required=True, help="single GPU UUID")
    parser.add_argument("--pci", required=True, help="expected CUDA PCI bus ID")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--cases", nargs="+", choices=["tube", "wedge", "wedge3d"],
                        default=["tube", "wedge", "wedge3d"])
    parser.add_argument("--one-column", action="store_true", help="also compare intentionally capped solves")
    parser.add_argument("--refine", action="store_true", help="also compare dt, dt/2, dt/4 at step 50")
    args = parser.parse_args()
    check(not args.refine or args.steps >= 50, "Time refinement needs at least 50 coarse steps")
    check(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.device) and args.steps > 0, "Invalid UUID or step count")
    args.out.mkdir(parents=True)
    os.environ.update(SU2_NEMO_LINEAR_REPORT="1", SU2_CUDA_LU_SGS="LEVEL")
    result = {"device": args.device, "pci": args.pci}
    for name in args.cases:
        case, folder = ImplicitCase(name), args.out / name
        run_pair(args, case, folder, args.steps)
        result[name] = d = verify(case, folder, args.steps)
        if args.refine:
            d["temporal_order"] = refine(args, name, folder)
        if args.one_column:
            d["one_column"] = check_preconditioner(args, case, folder / "one-column")
            if name == "wedge3d":
                class WideCase(ImplicitCase):
                    wedge_ny = 48
                wide = check_preconditioner(args, WideCase(name), folder / "wide")
                check(wide["max_width"] > 128, "Wide sweep was not exercised")
                d["wide"] = wide
        (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(name, "PASS", d["max_relative"], d["balance"]["gpu"], d["linear"]["max_true"], flush=True)


if __name__ == "__main__":
    main()
