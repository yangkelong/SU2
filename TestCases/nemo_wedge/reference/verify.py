#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Build a checked AIR-5 wedge reference from the independent executable. Standard library only."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

# Coordinates in mm. Keep away from the first incoming characteristic from the top boundary.
STATIONS = tuple(range(30, 49, 2))
BUDGETS = ("mass", "xmom", "ymom", "ev_budget", "NO_budget", "N_budget", "O_budget")
SPECIES = ("Y_N2", "Y_O2", "Y_NO", "Y_N", "Y_O")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def angles(y):
    """Least squares through the tip, then the tangent of a quadratic on the symmetric 36..48 mm stencil."""
    require(len(y) == len(STATIONS) and all(map(math.isfinite, y)), "Incomplete shock trace")

    def angle(x0, points):
        points = list(points)
        slope = math.fsum((x-x0)*v for x, v in points) / sum((x-x0)**2 for x, _ in points)
        return math.degrees(math.atan(slope))

    # On a symmetric stencil the linear term is orthogonal to both 1 and (x-42)^2.
    return (angle(12, zip(STATIONS, y)),
            angle(42, ((x, v) for x, v in zip(STATIONS, y) if abs(x-42) <= 6)))


def classical():
    """Independent weak branch of the perfect-gas theta-beta-M equation."""
    m, gamma, p = 4., 1.4, 20000.
    lo, hi = math.asin(1/m), math.radians(55.)
    for _ in range(64):
        beta = .5*(lo+hi)
        tangent = 2*(m*m*math.sin(beta)**2-1)/math.tan(beta)/(m*m*(gamma+math.cos(2*beta))+2)
        if tangent > math.tan(math.radians(10.)):
            hi = beta
        else:
            lo = beta
    return math.degrees(beta), 30*math.tan(beta), p*(1+2*gamma/(gamma+1)*((m*math.sin(beta))**2-1))


def states(path):
    with path.open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            q = {name: float(value) for name, value in row.items()}
            require(all(map(math.isfinite, q.values())), f"Nonfinite value at {path}:{i}")
            require(q["M"] > 1 and min(q[k] for k in ("rho", "p", "T", "Tv")) > 0, f"Bad state at {path}:{i}")
            require(min(q[k] for k in SPECIES) >= 0 and abs(sum(q[k] for k in SPECIES)-1) < 1.e-12,
                    f"Bad mass fractions at {path}:{i}")
            yield q


def read_front(folder):
    rows = list(states(folder/"front.csv"))
    require([r["x"] for r in rows] == [12+i*.25 for i in range(193)], f"Incomplete front in {folder}")
    require(rows[0]["y"] == 0 and all(a["y"] < b["y"] for a, b in zip(rows, rows[1:])),
            f"Detached or non-monotone front in {folder}")
    for r in rows:
        require(abs(r["jump"]) < 1.e-10, f"Shock jump defect at x={r['x']} in {folder}")
        if r["x"] <= STATIONS[-1]:
            require(r["domain_y"] > r["y"], f"Upper boundary can affect x={r['x']} in {folder}")
    return {r["x"]: r for r in rows}


def frozen_check(front):
    beta, y, p = classical()
    error = max(max(abs(r["p"]/p-1), abs(r["p_wall"]/p-1), abs(r["beta"]/beta-1),
                    abs(r["y"]-y*(x-12)/30)/y) for x, r in front.items())
    require(error < 5.e-11, f"Frozen theta-beta-M mismatch {error:g}")
    return error


def close_front(a, b, limits):
    for k, limit in zip(("beta", "y", "p", "p_wall"), limits):
        err = max(abs(r[k]-b[x][k]) for x, r in a.items())
        require(err < limit, f"Reference refinement {k}: {err:g} >= {limit:g}")


def extract(folder, front, n):
    """Only the full, finite-rate solution can supply the CFD comparison values."""
    s = front[42]
    inlet = list(states(folder/"inflow.csv"))
    require([r["x"] for r in inlet] == [i*.25 for i in range(241)], "Incomplete inflow")
    for r in inlet[48:]:
        dn = front[r["x"]]
        require(max(abs(r[k]-dn[k]) for k in SPECIES) < 1.e-12 and abs(r["Tv"]-dn["Tv"]) < 1.e-8,
                f"Composition or Tv discontinuity at x={r['x']}")
    up = inlet[168]
    require(s["y"] < 15 < up["domain_y"], "Invalid upstream probe")
    profile = [r for r in states(folder/"profiles.csv") if r["x"] == 42]
    require(len(profile) == n+1 and abs(profile[-1]["y"]-s["y"]) < 1.e-10
            and abs(profile[-1]["p"]-s["p"]) < 1.e-6 and abs(profile[0]["p"]-s["p_wall"]) < 1.e-6
            and all(a["y"] < b["y"] for a, b in zip(profile, profile[1:])), "Invalid profile at 42 mm")
    a, b = next((a, b) for a, b in zip(profile, profile[1:]) if a["y"] <= 8 <= b["y"])
    w = (8-a["y"])/(b["y"]-a["y"])
    inner = {k: (1-w)*a[k]+w*b[k] for k in ("p", "Tv", "Y_O")}
    y = [front[x]["y"] for x in STATIONS]
    fit, local = angles(y)
    truth = dict(intervals=n, x_mm=STATIONS, y_mm=y, beta_fit_deg=fit, beta_local_deg=local,
                 beta_tangent_deg=s["beta"], y42_mm=s["y"], p1_Pa=up["p"], p2_Pa=s["p"], wall_Pa=s["p_wall"],
                 p8_Pa=inner["p"], Tv8_K=inner["Tv"], Y_O8=inner["Y_O"],
                 max_jump=max(abs(r["jump"]) for r in front.values()),
                 max_balance=max(abs(r[k]) for r in front.values() for k in BUDGETS))
    # Guard against common-mode drift in both refinement levels. Values are from the independent
    # 384-interval calculation, never from SU2. Limits allow the standard 48-interval truncation error.
    for key, expected, tol in (("beta_tangent_deg", 21.40704555, 2.e-5), ("y42_mm", 11.96118528, 1.e-5),
                               ("p2_Pa", 46558.14084, .1), ("wall_Pa", 47516.08164, .1),
                               ("p1_Pa", 19436.32167, .02), ("Y_O8", 5.303586e-5, 1.e-7)):
        require(abs(truth[key]-expected) < tol, f"Wrong AIR-5 reference {key}={truth[key]}, expected {expected} ± {tol}")
    require(truth["max_balance"] < 1.e-6, f"Integral defect {truth['max_balance']}")
    return truth


def generate(binary, root, extended=False):
    root.mkdir(parents=True)

    def solve(name, n, model="full", seed=1.e-9, factor=.32):
        path = root/name
        subprocess.run([str(binary.resolve()), str(path), model, str(n), str(seed), str(factor)],
                       check=True, timeout=300)
        return read_front(path)

    frozen = frozen_check(solve("frozen", 16, "frozen"))
    coarse = solve("full24", 24)
    fine = solve("full48", 48)
    close_front(coarse, fine, (2.e-5, 5.e-6, .1, .1))
    n = 48
    if extended:
        relax = solve("vt96", 96, "relaxation")
        require(relax[42]["Y_O"] == 0 and relax[42]["Tv"] > 1800, "Incorrect VT-only reference")
        base = solve("full96", 96)
        limits = (2.e-6, 1.e-6, .02, .02)
        close_front(solve("seed96", 96, seed=1.e-11), base, limits)
        close_front(solve("dx96", 96, factor=.16), base, limits)
        n = 384
        fine = solve("full384", n)
        close_front(solve("full192", 192), fine, limits)
    truth = extract(root/f"full{n}", fine, n)
    truth["frozen_error"] = frozen
    (root/"truth.json").write_text(json.dumps(truth, indent=2, allow_nan=False)+"\n")
    print(f"PASS independent reference: frozen error {frozen:.3g}, jump {truth['max_jump']:.3g}, "
          f"budget {truth['max_balance']:.3g}", flush=True)
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="New directory for reference CSVs and truth.json")
    ap.add_argument("--extended", action="store_true", help="Check seed and step size, refine through N=384")
    opt = ap.parse_args()
    if opt.out:
        generate(opt.binary, opt.out, opt.extended)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            generate(opt.binary, Path(tmp)/"reference", opt.extended)
