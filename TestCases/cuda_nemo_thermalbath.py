#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare native SU2 and CUDA NEMO on both closed N2 baths. Requires NumPy."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import numpy as np

CASES = dict(frozen="frozen/thermalbath_frozen.cfg", reacting="finitechemistry/thermalbath.cfg")
SCALARS = ["Density_0", "Density_1", "Energy", "Energy_ve", "Temperature_tr", "Temperature_ve", "Pressure"]
ZERO_FIELDS = ["Momentum", "Velocity", "Mach"]
LIMITS = dict(relative=1.e-9, conservation=1.e-12, absolute_zero=1.e-9, scaled_rms=1.e-8)
DT = 1.e-9


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def mesh():
    lines = ["NDIME= 2", "NELEM= 25"]
    for j in range(5):
        for i in range(5):
            k = j * 6 + i
            lines.append(f"9 {k} {k+1} {k+7} {k+6} {j*5+i}")
    lines.append("NPOIN= 36")
    for k in range(36):
        lines.append(f"{(k%6)/5:g} {(k//6)/5:g} {k}")
    lines.append("NMARK= 4")
    for name, start, step in [("bottom", 0, 1), ("right", 5, 6), ("top", 35, -1), ("left", 30, -6)]:
        lines.extend([f"MARKER_TAG= {name}", "MARKER_ELEMS= 5"])
        for i in range(5):
            k = start + i * step
            lines.append(f"3 {k} {k+step}")
    return "\n".join(lines) + "\n"


def initial():
    # SI. Independent closed-bath reference at t=0, not the first output step.
    y, z = 0.666667, 0.333333
    r = 8314.4598 / 14.0067
    rho = 101325.0 / (30000.0 * r * (0.5 * y + z))
    # At 1000 K the N2 electronic term is below one ulp of its vibrational energy.
    e2 = 0.5 * r * 3395.0 / math.expm1(3.395)
    a, b = 27664.6964558198, 41493.0931356021
    p, q = 10 * math.exp(-a / 1000), 6 * math.exp(-b / 1000)
    e1 = r * (p * a + q * b) / (4 + p + q)
    energy = rho * (y * (1.25 * r * 30000 + e2) + z * (1.5 * r * 30000 + e1 + 3.36e7))
    return rho, energy


def run(args, case, gpu):
    dest = args.out / case / ("gpu" if gpu else "cpu")
    dest.mkdir(parents=True)
    cfg = (Path(__file__).resolve().parent / "nonequilibrium/thermalbath" / CASES[case]).read_text()
    changes = dict(TIME_ITER=args.steps, TABULAR_FORMAT="CSV", OUTPUT_FILES="(PARAVIEW)", OUTPUT_WRT_FREQ=1,
                   VOLUME_OUTPUT="(COORDINATES,SOLUTION,PRIMITIVE)", VOLUME_OUTPUT_PRECISION="DOUBLE",
                   OUTPUT_PRECISION=16, HISTORY_WRT_FREQ_TIME=1)
    if gpu:
        changes.update(ENABLE_CUDA="YES", CUDA_FLOW="YES")
    for key, value in changes.items():
        cfg = re.sub(rf"(?m)^[ \t]*{key}\s*=.*$", "", cfg)
        cfg += f"\n{key}= {value}\n"
    (dest / "run.cfg").write_text(cfg)
    (dest / "5x5Mesh.su2").write_text(mesh())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device if gpu else "", SU2_CUDA_GPUS="1", OMP_NUM_THREADS="1")
    cmd = [str(args.gpu.resolve()), "-t", "1"] if gpu else [str(args.cpu.resolve())]
    log = dest / "solver.log"
    with log.open("w") as f:
        ret = subprocess.run(cmd + ["run.cfg"], cwd=dest, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=180)
    output = log.read_text()
    require(ret.returncode == 0 and "Exit Success" in output, f"SU2 failed, see {log}")
    if gpu:
        require(f"[CUDA_NEMO] PCI={args.pci} N2 {case} nodes=36 edges=60" in output, f"Wrong GPU/path in {log}")
    else:
        require("[CUDA_NEMO]" not in output, f"Invalid CPU reference in {log}")
    return dest


def fields(path):
    # Read SU2's appended Float64 arrays directly. No precision loss from text formatting.
    raw = path.read_bytes()
    start = raw.index(b"_", raw.index(b"<AppendedData")) + 1
    xml = raw[:start].decode()
    require('byte_order="LittleEndian"' in xml and 'header_type="UInt64"' in xml, "Unexpected VTU encoding")
    data = {}
    for name, nc, offset in re.findall(r'<DataArray type="Float64" Name="([^"]*)" NumberOfComponents=\s*"(\d+)" offset="(\d+)"', xml):
        if name not in SCALARS + ZERO_FIELDS + [""]:
            continue
        pos = start + int(offset)
        length, = struct.unpack_from("<Q", raw, pos)
        require(length == 36 * int(nc) * 8, f"Unexpected array length in {path}")
        val = np.frombuffer(raw, dtype="<f8", count=length // 8, offset=pos + 8).reshape(36, int(nc))
        require(np.isfinite(val).all(), f"Nonfinite {name} in {path}")
        data[name] = val.squeeze()
    require(len(data) == len(SCALARS) + len(ZERO_FIELDS) + 1, f"Incomplete Float64 fields in {path}")
    return data


def history(folder, steps):
    with (folder / "history.csv").open() as f:
        reader = csv.reader(f, skipinitialspace=True)
        keys = [k.strip() for k in next(reader)]
        vals = np.array(list(reader), dtype=float)
    require(len(vals) == steps and np.array_equal(vals[:, keys.index("Time_Iter")], np.arange(steps))
            and np.isfinite(vals).all(), f"Incomplete history in {folder}")
    return {k: 10 ** vals[:, i] for i, k in enumerate(keys) if k.startswith("rms[")}


def compare(args, case, cpu, gpu):
    rho, energy = initial()
    maxima, drift, rms = {}, {}, {}
    series = []
    for it in range(args.steps):
        c, g = [fields(folder / f"test_flow_{it:05d}.vtu") for folder in (cpu, gpu)]
        require(np.array_equal(c[""], g[""]), "Coordinate mismatch")
        xy = c[""][:, :2]
        vol = np.prod(np.where((xy == 0) | (xy == 1), 0.1, 0.2), axis=1)
        require(abs(vol.sum() - 1) < 1.e-14, "Wrong dual areas")
        for fields_at_step in (c, g):
            mass = fields_at_step["Density_0"] + fields_at_step["Density_1"]
            fields_at_step["YN2"] = fields_at_step["Density_0"] / mass
            fields_at_step["YN"] = fields_at_step["Density_1"] / mass
        row = {"updates": it + 1, "time_s": (it + 1) * DT}
        for name in SCALARS + ["YN2", "YN"] + ZERO_FIELDS:
            err = np.abs(c[name] - g[name])
            if name not in ZERO_FIELDS:
                require(np.all(c[name] > 0) and np.all(g[name] > 0), f"Nonpositive {name}")
                err /= c[name]
            maxima[name] = max(maxima.get(name, 0.), float(err.max()))
            row["maxerr_" + name] = float(err.max())
        for side, f in [("cpu", c), ("gpu", g)]:
            mass = f["Density_0"] + f["Density_1"]
            for name in SCALARS:
                row[side + "_" + name] = vol @ f[name]
            row[side + "_YN2"] = (vol @ f["Density_0"]) / (vol @ mass)
            checks = {"mass": abs(vol @ mass / rho - 1), "total_energy": abs(vol @ f["Energy"] / energy - 1),
                      "local_mass": np.max(abs(mass / rho - 1)), "local_energy": np.max(abs(f["Energy"] / energy - 1))}
            if case == "frozen":
                for k, y in enumerate([0.666667, 0.333333]):
                    checks[f"species_{k}"] = np.max(abs(f[f"Density_{k}"] / (rho * y) - 1))
            for name, val in checks.items():
                key = side + "_" + name
                drift[key] = max(drift.get(key, 0.), float(val))
                row[key] = float(val)
            for name in ZERO_FIELDS:
                require(np.abs(f[name]).max() < LIMITS["absolute_zero"], f"Nonstationary bath {side}")
        series.append(row)
    with (args.out / case / "trace.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=series[0].keys())
        w.writeheader()
        w.writerows(series)
    hc, hg = [history(folder, args.steps) for folder in (cpu, gpu)]
    expected = {"rms[Rho_0]", "rms[Rho_1]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "rms[RhoEve]"}
    require(hc.keys() == hg.keys() == expected, "Unexpected residual fields")
    active = ["rms[RhoEve]"] + ([] if case == "frozen" else ["rms[Rho_0]", "rms[Rho_1]"])
    for name in hc:
        diff = float(np.abs(hc[name] - hg[name]).max())
        rms[name] = diff / float(hc[name].max()) if name in active else diff
    return dict(max_errors=maxima, conservation=drift, rms_errors=rms, active=active, last=series[-1])


def validate(case, result):
    for k, v in result["max_errors"].items():
        require(v <= LIMITS["absolute_zero" if k in ZERO_FIELDS else "relative"], f"{case} {k} error {v}")
    for k, v in result["rms_errors"].items():
        require(v <= LIMITS["scaled_rms" if k in result["active"] else "absolute_zero"], f"{case} {k} error {v}")
    require(max(result["conservation"].values()) <= LIMITS["conservation"], "Conservation failed")
    for side in ["cpu", "gpu"]:
        f = result["last"]
        require(f[side + "_Temperature_tr"] < 30000 and f[side + "_Temperature_ve"] > 1000, "No VT exchange")
        if case == "reacting":
            require(abs(f[side + "_YN2"] - 0.666667) > 1.e-10, "No chemistry")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cpu", "gpu", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--steps", type=int, default=11)
    p.add_argument("--device", required=True, help="one full GPU UUID")
    p.add_argument("--pci", required=True, help="expected CUDA bus ID, e.g. 0000:32:00.0")
    a = p.parse_args()
    require(re.fullmatch(r"GPU-[A-Fa-f0-9-]{36}", a.device) and a.steps > 0, "Specify a single UUID and positive steps")
    a.out.mkdir(parents=True)
    results = dict(steps=a.steps, dt_s=DT, device=a.device, pci=a.pci, limits=LIMITS, initial=initial())
    for case in CASES:
        results[case] = compare(a, case, run(a, case, False), run(a, case, True))
        (a.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for case in CASES:
        validate(case, results[case])
        print(case, "PASS", results[case]["max_errors"], results[case]["conservation"])


if __name__ == "__main__":
    main()
