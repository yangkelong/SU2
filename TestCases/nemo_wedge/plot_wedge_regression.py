#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Optional static figure from a passed CPU/GPU wedge regression. Requires Matplotlib."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_nemo_air5 import read_field
from cuda_nemo_grid import RefinedWedge
from cuda_nemo_grid_analysis import profile
from reference.verify import require, states


def plot(root, output):
    report = json.loads((root/"report.json").read_text())
    require(report["passed"] and "cpu_gpu" in report, "Need a passed CPU/GPU pair")
    ref = json.loads((root/"reference/truth.json").read_text())
    m = report["cpu"]["measured"]
    nx, dim = report["cpu"]["nx"], report["cpu"]["dim"]
    case = RefinedWedge(dim, nx, "cpu")
    curves = {}
    for lane in ("cpu", "gpu"):
        data = read_field(root/report[lane]["folder"]/"field.vtu", case)
        curves[lane] = profile(case, data[:, 11]*.001, 42.)
    post = [q for q in states(root/"reference"/f"full{ref['intervals']}"/"profiles.csv") if q["x"] == 42.]
    yy = [q["y"] for q in post]+[ref["y42_mm"], 16.]
    pp = [q["p"]*.001 for q in post]+[ref["p1_Pa"]*.001]*2
    ink, blue, orange, teal = "#172f47", "#17558d", "#cf5c15", "#087567"
    mpl.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#a7b7c6",
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.titleweight": "bold", "axes.titlecolor": ink})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.95), gridspec_kw={"width_ratios": [1, 1.28]})
    fig.subplots_adjust(left=.076, right=.99, bottom=.16, top=.78, wspace=.25)
    fig.text(.035, .922, f"AIR-5   /   {dim}D compression wedge     ·     M = 4     ·     10°     ·     "
             f"{nx} × {case.ny}" + (f" × {case.nz}" if dim == 3 else ""), fontsize=15, weight="bold")
    for ax in a, b:
        ax.grid(axis="y", color="#dce5ed", lw=.7)
        ax.set_axisbelow(True)
    a.set_title("Shock position relative to fitted front", loc="left", pad=12)
    x = np.array(ref["x_mm"])
    band = np.array(m["spacing_mm"])*report["cpu"]["checks"]["max_error_cells"]["limit"]
    a.fill_between(x, -band, band, color="#edf4f9", label="Station tolerance")
    a.axhline(0, color=teal, lw=1.8)
    for lane, color in (("cpu", blue), ("gpu", orange)):
        style = dict(lw=2.) if lane == "cpu" else dict(ls="none", marker="o", mfc="none", mew=1.5, ms=6.2)
        delta = np.array(report[lane]["measured"]["y_mm"])-ref["y_mm"]
        a.plot(x, delta, color=color, label=lane.upper(), **style)
        y, p = curves[lane]
        b.plot(y, p, color=color, **style)
    a.set(xlabel="x  (mm)", ylabel="35 kPa crossing − fitted position  (mm)",
          xticks=x[::2].tolist()+[48], xlim=(29.6, 48.4), ylim=(-1.22*max(band), 1.22*max(band)))
    a.annotate(f"{m['y42_mm']-ref['y42_mm']:+.3f} mm", (42, m["y42_mm"]-ref["y42_mm"]),
               xytext=(42, -max(band)*.83), ha="center", color=blue,
               arrowprops=dict(arrowstyle="-", color=blue, shrinkB=5))
    a.legend(loc="upper center", ncol=3, frameon=False, fontsize=10, columnspacing=1.1)
    b.set_title("Pressure across the shock at x = 42 mm", loc="left", pad=12)
    b.plot(yy, pp, color=teal, lw=1.8, ls="--", label="Fitted reference")
    b.set(xlabel="y  (mm)", ylabel="Static pressure  (kPa)", ylim=(16, 54), xlim=(5, 16))
    b.set_xticks(range(6, 17, 2))
    y, p = curves["cpu"]
    z = (m["y42_mm"]-y)/(y[1]-y[0])
    fit = (z >= 4) & (z <= 10)
    coef = np.polyfit(y[fit], p[fit], 1)
    end = [min(y[fit]), m["y42_mm"]]
    b.plot(end, np.polyval(coef, end), lw=1.4, ls=":", color=ink)
    b.scatter(y[fit], p[fit], marker=".", color=ink, s=12, zorder=4)
    b.annotate("One-sided fit", (np.mean(y[fit]), np.mean(p[fit])), (7.5, 39.5), ha="center",
               arrowprops=dict(arrowstyle="-", color=ink, shrinkB=5))
    b.annotate(f"Peak  {m['peak_Pa']*.001:.2f}", (m["peak_y_mm"], .001*m["peak_Pa"]), (8.8, 51.4),
               ha="center", color=blue, arrowprops=dict(arrowstyle="-", color=blue, shrinkB=5))
    b.annotate(f"Post-shock\n{ref['p2_Pa']*.001:.3f} kPa", (ref["y42_mm"], ref["p2_Pa"]*.001),
               (13.35, 46), va="center", color=teal, arrowprops=dict(arrowstyle="-", color=teal))
    b.legend(loc="lower left", frameon=False)
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    plot(options.run, options.output)
