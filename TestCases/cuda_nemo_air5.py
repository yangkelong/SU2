#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""AIR-5 shock tube and Mach 4 compression ramp. NumPy and two SU2_CFD binaries required."""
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

Y0 = np.array([0.77, 0.23, 0., 0., 0.])
MASS = np.array([28.0134, 31.9988, 30.0061, 14.0067, 15.9994])
R = 8314.4598 / MASS
CV = R * [2.5, 2.5, 2.5, 1.5, 1.5]
# Initial gas has N2 and O2 only. Use the neutral electronic partition sums
# from CSU2TCLib to construct the two conserved states without a solver step.
LEVELS = [
    (3395., [0, 72231.565140952, 85778.62640384, 86050.2671616, 95351.186278744, 98056.357022032,
             99682.676569352, 104897.64677152, 111648.95552, 122583.64704, 124885.68736, 128247.615818832,
             133806.0936, 140429.63911072, 150495.88592], [1,3,6,6,3,1,2,2,5,1,6,6,10,6,6]),
    (2239., [0, 11391.560197008, 18984.739478264, 47559.735766392, 49912.420973432,
             50922.685755616, 71898.632559672], [3,2,1,1,6,3,3])]
GAMMA = 1 + (Y0 @ R) / (Y0 @ CV)
WEDGE = (20000., 3000., 1800., 4.)
LEFT = (100000., 7000., 2500., 0.)
RIGHT = (10000., 1500., 1000., 0.)


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def state(p, t, tv, mach):
    rho = p / ((Y0 @ R) * t)
    speed = mach * math.sqrt(GAMMA * p / rho)
    eve = 0.
    for s, (theta, levels, weights) in enumerate(LEVELS):
        q = np.exp(-np.array(levels) / tv) * weights
        eve += Y0[s] * R[s] * (theta / math.expm1(theta / tv) + q @ levels / q.sum())
    energy = (Y0 @ CV) * t + eve + .5 * speed**2
    return rho * np.r_[Y0, speed, 0., 0., energy, eve]


class Case:
    scheme = 'explicit'
    wedge_ny = 24

    def __init__(self, name):
        self.name = name
        self.tube = name == "tube"
        self.dim = 3 if name == "wedge3d" else 2
        self.nx, self.ny, self.dt = (159, 2, 3.e-8) if self.tube else (60, self.wedge_ny, 3.5e-8)
        self.first = int(self.tube)
        nx, ny = self.nx, self.ny
        x = np.arange(nx + 1) * .001
        wall = np.zeros_like(x) if self.tube else np.maximum(x - .012, 0) * math.tan(math.radians(10))
        y = np.linspace(wall, np.full_like(x, .002 if self.tube else .028), ny + 1)
        self.xy = np.column_stack((np.tile(x, ny + 1), y.ravel()))
        idx = np.arange(len(self.xy)).reshape(ny + 1, nx + 1)
        k = idx[:-1, :-1].ravel()
        self.cells = np.column_stack((k, k + 1, k + nx + 2, k + nx + 1))
        self.bounds = {"wall": idx[0], "exit": idx[:, -1], "top": idx[-1, ::-1], "inlet": idx[::-1, 0]}
        self.faces = {tag: np.column_stack((edge[:-1], edge[1:])) for tag, edge in self.bounds.items()}
        if self.dim == 3:
            # Extrude the same footprint, preserving point order within each z plane.
            count = len(self.xy)
            self.xy = np.column_stack((np.tile(self.xy, (3, 1)), np.repeat([0., .001, .002], count)))
            for tag, edges in self.faces.items():
                quad = np.column_stack((edges, edges[:, ::-1] + count))
                self.faces[tag] = np.vstack((quad, quad + count))
            self.faces["front"] = self.cells[:, ::-1]
            self.faces["back"] = self.cells + 2 * count
            hexa = np.column_stack((self.cells, self.cells + count))
            self.cells = np.vstack((hexa, hexa + count))
        if self.tube:
            self.u0 = np.where(self.xy[:, :1] < .0795, state(*LEFT), state(*RIGHT))
        else:
            self.u0 = np.tile(state(*WEDGE), (len(self.xy), 1))

    def write(self, path, steps, device):
        path.mkdir(parents=True)
        with (path / "mesh.su2").open("w") as f:
            print(f"NDIME= {self.dim}\nNELEM= {len(self.cells)}", file=f)
            for k, cell in enumerate(self.cells):
                print(9 if self.dim == 2 else 12, *cell, k, file=f)
            print(f"NPOIN= {len(self.xy)}", file=f)
            for k, xy in enumerate(self.xy):
                print(*xy, k, file=f)
            print(f"NMARK= {len(self.faces)}", file=f)
            for tag, faces in self.faces.items():
                print(f"MARKER_TAG= {tag}\nMARKER_ELEMS= {len(faces)}", file=f)
                for face in faces:
                    print(3 if self.dim == 2 else 9, *face, file=f)
        if self.tube:
            fields = ["PointID", "x", "y"] + [f"Density_{s}" for s in range(5)]
            fields += ["Momentum_x", "Momentum_y", "Energy", "Energy_ve"]
            with (path / "initial_00000.csv").open("w") as f:
                print(",".join(f'"{s}"' for s in fields), file=f)
                for k, (xy, u) in enumerate(zip(self.xy, self.u0)):
                    print(k, *xy, *u[:7], *u[8:], sep=",", file=f)
            boundary = """RESTART_SOL= YES
RESTART_ITER= 1
SOLUTION_FILENAME= initial
READ_BINARY_RESTART= NO
MARKER_SYM= (wall, exit, top, inlet)"""
        else:
            speed = state(*WEDGE)[5] / state(*WEDGE)[:5].sum()
            boundary = f"""MARKER_EULER= (wall)
MARKER_MONITORING= (wall)
MARKER_FAR= (top)
MARKER_SUPERSONIC_OUTLET= (exit)
MARKER_SUPERSONIC_INLET= (inlet, 3000, 20000, {speed:.17g}, 0, 0)
INLET_GAS_COMPOSITION= (0.77, 0.23, 0, 0, 0)
INLET_TEMPERATURE_VE= 1800
REF_AREA= {0.06 if self.dim == 2 else .00012}
HISTORY_OUTPUT= (ITER, RMS_RES, LIFT, DRAG)"""
            if self.dim == 3:
                boundary = boundary.replace("LIFT, DRAG", "LIFT, DRAG, SIDEFORCE")
                boundary += "\nMARKER_SYM= (front, back)"
        p, t, tv, mach = RIGHT if self.tube else WEDGE
        cfg = f"""SOLVER= NEMO_EULER
MATH_PROBLEM= DIRECT
FLUID_MODEL= SU2_NONEQ
GAS_MODEL= AIR-5
GAS_COMPOSITION= (0.77, 0.23, 0, 0, 0)
FROZEN_MIXTURE= NO
VT_RESIDUAL_LIMITING= NO
MACH_NUMBER= {mach}
AOA= 0
FREESTREAM_PRESSURE= {p}
FREESTREAM_TEMPERATURE= {t}
FREESTREAM_TEMPERATURE_VE= {tv}
{boundary}
MESH_FILENAME= mesh.su2
TIME_DOMAIN= YES
TIME_MARCHING= TIME_STEPPING
TIME_STEP= {self.dt:.17g}
TIME_ITER= {steps+self.first}
MAX_TIME= 0.01
UNST_CFL_NUMBER= 0
CONV_NUM_METHOD_FLOW= AUSM
MUSCL_FLOW= NO
TIME_DISCRE_FLOW= EULER_EXPLICIT
NUM_METHOD_GRAD= GREEN_GAUSS
CONV_STARTITER= {steps+10}
TABULAR_FORMAT= CSV
OUTPUT_FILES= (PARAVIEW)
VOLUME_FILENAME= field
VOLUME_OUTPUT= (COORDINATES,SOLUTION,PRIMITIVE)
VOLUME_OUTPUT_PRECISION= DOUBLE
OUTPUT_PRECISION= 16
OUTPUT_WRT_FREQ= 1
HISTORY_WRT_FREQ_TIME= 1
SCREEN_WRT_FREQ_TIME= 100
"""
        if device:
            cfg += "ENABLE_CUDA= YES\nCUDA_FLOW= YES\n"
        (path / "run.cfg").write_text(cfg)

    def run(self, path, steps, exe, device=None, pci=None):
        self.write(path, steps, device)
        cmd = [str(exe.resolve())] + (["-t", "1"] if device else []) + ["run.cfg"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "", OMP_NUM_THREADS="1", SU2_CUDA_GPUS="1")
        log = path / "solver.log"
        with log.open("w") as f:
            result = subprocess.run(cmd, cwd=path, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=300)
        text = log.read_text()
        check(result.returncode == 0 and "Exit Success" in text, f"Solver failure in {log}")
        if device:
            check(f"[CUDA_NEMO] PCI={pci} AIR-5 reacting nodes={len(self.xy)}" in text and
                  f"FP64 AUSM {self.scheme} {self.dim}D" in text, f"Wrong backend in {log}")
        else:
            check("[CUDA_NEMO]" not in text, f"Invalid CPU baseline in {log}")


def read_field(path, case):
    raw = path.read_bytes()
    start = raw.index(b"_", raw.index(b"<AppendedData")) + 1
    header = raw[:start].decode()
    check('byte_order="LittleEndian"' in header and 'header_type="UInt64"' in header, "Unsupported VTU")
    vals = {}
    for name, nc, offset in re.findall(r'<DataArray type="Float64" Name="([^"]*)" NumberOfComponents=\s*"(\d+)" offset="(\d+)"', header):
        pos = start + int(offset)
        length, = struct.unpack_from("<Q", raw, pos)
        check(length == 8 * int(nc) * len(case.xy), f"Bad data length {path}")
        arr = np.frombuffer(raw, dtype="<f8", count=length//8, offset=pos+8)
        vals[name] = arr.reshape(len(case.xy), int(nc)).squeeze()
    check(np.array_equal(vals[""][:, :case.dim], case.xy), f"Coordinates differ in {path}")
    u = np.column_stack([vals[f"Density_{i}"] for i in range(5)] +
                        [vals["Momentum"], vals["Energy"], vals["Energy_ve"]])
    rho = u[:, :5].sum(axis=1)
    fields = np.column_stack([u, rho, vals["Pressure"], vals["Temperature_tr"], vals["Temperature_ve"],
                              vals["Velocity"], vals["Mach"], u[:, :5] / rho[:, None]])
    check(np.isfinite(fields).all() and np.min(u[:, :5]) >= 0 and np.min(fields[:, 8:14]) > 0,
          f"Invalid state in {path}")
    return fields


NAMES = ["rho_N2", "rho_O2", "rho_NO", "rho_N", "rho_O", "rhoU", "rhoV", "rhoW", "rhoE", "rhoEve",
         "rho", "P", "T", "Tve", "U", "V", "W", "Mach", "Y_N2", "Y_O2", "Y_NO", "Y_N", "Y_O"]


def geometry(case):
    """Median dual via vertex-midpoint-centroid triangles or their 3-D tetrahedral analogues."""
    points = case.xy[case.cells]
    center = points.mean(axis=1, keepdims=True)
    if case.dim == 2:
        a = np.roll(points, -1, axis=1) - points
        b = center - points
        d = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
        shares = (d + np.roll(d, 1, axis=1)) / 4
    else:
        shares = np.zeros(case.cells.shape)
        for face in [[0,1,2,3], [4,5,6,7], [0,1,5,4], [1,2,6,5], [2,3,7,6], [3,0,4,7]]:
            v = points[:, face]
            mid = v.mean(axis=1, keepdims=True)
            for shift in (1, -1):
                a = (np.roll(v, shift, axis=1) - v) * .5
                shares[:, face] += abs((np.cross(a, mid-v) * (center-v)).sum(2)) / 6
    vol = np.bincount(case.cells.ravel(), weights=shares.ravel())
    normals = {}
    for tag, faces in case.faces.items():
        v = case.xy[faces]
        if case.dim == 2:
            dx, dy = (v[:, 1] - v[:, 0]).T
            half = np.column_stack((dy, -dx, np.zeros_like(dx))) * .5
            portion = np.stack((half, half), axis=1)
        else:
            center = v.mean(axis=1, keepdims=True)
            portion = np.cross(np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1), center - v) / 4
        normal = np.zeros((len(case.xy), 3))
        np.add.at(normal, faces, portion)
        ids = np.unique(faces)
        normals[tag] = ids, normal[ids]
    check(vol.min() > 0 and np.linalg.norm(sum(n.sum(0) for _, n in normals.values())) < 1e-14,
          "Invalid control volumes or surface closure")
    return vol, normals


def conserved(u):
    # Element densities in kg/m^3. NO contributes to both elements.
    nitrogen = u[:, 0] + u[:, 3] + u[:, 2] * MASS[3] / MASS[2]
    oxygen = u[:, 1] + u[:, 4] + u[:, 2] * MASS[4] / MASS[2]
    return np.column_stack([u[:, :5].sum(axis=1), nitrogen, oxygen, u[:, 5:9]])


def gas(u):
    sp = u[:, :5]
    rho = sp.sum(1)
    velocity = u[:, 5:8] / rho[:, None]
    internal = u[:, 8] - .5 * (u[:, 5:8] * velocity).sum(1) - u[:, 9]
    t = (internal - (sp[:, 2:] * [3.e6, 3.36e7, 1.54e7]).sum(1)) / (sp * CV).sum(1)
    p = t * (sp * R).sum(1)
    a = np.sqrt((1 + (sp * R).sum(1) / (sp * CV).sum(1)) * p / rho)
    return p, velocity, a


def external_flux(case, normals, u, exterior=None):
    # Independently reconstruct the boundary flux from the previous conservative
    # solution. No interior residual, chemistry rate or solver flux is used here.
    pressure, velocity, sound = gas(u)
    q = conserved(u)
    flux = np.zeros(q.shape[1])
    for name, (idx, normal) in normals.items():
        p = pressure[idx]
        if case.tube or name in ("wall", "front", "back"):
            flux[3:6] += (p[:, None] * normal).sum(axis=0)
            continue
        area = np.linalg.norm(normal, axis=1)
        nhat = normal / area[:, None]
        left = q[idx].copy()
        left[:, -1] += p
        vl = (velocity[idx] * nhat).sum(1)
        if name == "exit":  # both states equal
            check(np.all(vl > sound[idx]), "Outlet is not supersonic")
            f = left * vl[:, None]
            pf = p
        else:
            # The default inflow and far field have the same Mach 4 state.
            inf = state(*WEDGE)[None, :] if exterior is None else exterior[name]
            pr, ur, ar = gas(inf)
            right = conserved(inf)
            right[:, -1] += pr
            ml = vl / sound[idx]
            mr = (ur * nhat).sum(1) / ar
            plus = np.where(abs(ml) <= 1, .25 * (ml + 1)**2, np.maximum(ml, 0))
            minus = np.where(abs(mr) <= 1, -.25 * (mr - 1)**2, np.minimum(mr, 0))
            mf = plus + minus
            pf = p * np.where(abs(ml) <= 1, plus * (2 - ml), ml > 0)
            pf += pr * np.where(abs(mr) <= 1, -minus * (2 + mr), mr < 0)
            f = np.maximum(mf, 0)[:, None] * sound[idx, None] * left + np.minimum(mf, 0)[:, None] * ar * right
        f[:, 3:6] += pf[:, None] * nhat
        flux += (area[:, None] * f).sum(axis=0)
    return flux


BUDGET = ("mass", "nitrogen", "oxygen", "mom_x", "mom_y", "mom_z", "energy")


def history(path, case, steps):
    file, = path.glob("history*.csv")
    with file.open() as f:
        reader = csv.reader(f, skipinitialspace=True)
        names = [s.strip() for s in next(reader)]
        data = np.array(list(reader), dtype=float)
    check(np.array_equal(data[:, names.index("Time_Iter")], np.arange(steps) + case.first),
          f"Time step mismatch in {file}")
    check(np.isfinite(data).all(), f"Nonfinite history in {file}")
    rms = {k: 10 ** data[:, i] for i, k in enumerate(names) if k.startswith("rms[")}
    forces = {k: data[:, i] for i, k in enumerate(names) if k in ("CL", "CD", "CSF")}
    return rms, forces


def compare(case, cpu, gpu, steps, out, boundary_correction=None):
    out.mkdir(exist_ok=True, parents=True)
    vol, normals = geometry(case)
    initial = (vol[:, None] * conserved(case.u0)).sum(0, dtype=np.longdouble)
    scales = initial.copy()
    # Use a nonzero momentum scale even for the stationary shock tube.
    scales[3:6] = initial[0] * max(np.max(gas(case.u0)[2]), np.max(abs(gas(case.u0)[1])))
    old = {"cpu": case.u0, "gpu": case.u0}
    integral = {side: np.zeros_like(initial) for side in old}
    worst = {side: np.zeros_like(initial) for side in old}
    peak, difference = np.zeros(len(NAMES)), np.zeros(len(NAMES))
    rel = np.zeros(5)
    rows = []
    for i in range(steps):
        row = {"step": i+1, "elapsed_s": (i+1)*case.dt}
        for side, folder in (("cpu", cpu), ("gpu", gpu)):
            f = read_field(folder / f"field_{i+case.first:05d}.vtu", case)
            integral[side] += case.dt * external_flux(case, normals, old[side])
            if boundary_correction is not None:
                boundary_correction(case, normals, old[side], f, side, row, integral[side])
            total = (vol[:, None] * conserved(f)).sum(0, dtype=np.longdouble)
            balance = abs(total - initial + integral[side]) / scales
            worst[side] = np.maximum(worst[side], balance)
            for j, key in enumerate(BUDGET):
                row[f"{side}_{key}"] = float(total[j])
                row[f"{side}_{key}_net_out"] = float(integral[side][j])
                row[f"{side}_{key}_error"] = float(balance[j])
            old[side] = f
        a, b = old.values()
        d = np.abs(a - b)
        peak = np.maximum(peak, abs(a).max(0))
        difference = np.maximum(difference, d.max(0))
        # Pointwise relative error only for strictly positive macroscopic fields.
        cols = [8, 10, 11, 12, 13]
        rel = np.maximum(rel, (d[:, cols] / a[:, cols]).max(0))
        row.update({"abs_" + k: v for k, v in zip(NAMES, d.max(0))})
        rows.append(row)
    with (out / "trace.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (hc, fc), (hg, fg) = [history(path, case, steps) for path in (cpu, gpu)]
    check(hc.keys() == hg.keys() and len(hc) == 7 + case.dim, "Incomplete residual history")
    expected = set() if case.tube else ({"CL", "CD"} if case.dim == 2 else {"CL", "CD", "CSF"})
    check(fc.keys() == fg.keys() == expected, "Incomplete force history")
    forces = {k: dict(cpu=float(fc[k][-1]), gpu=float(fg[k][-1]), max_abs=float(abs(fc[k]-fg[k]).max()))
              for k in expected}
    zero = {"rms[RhoV]"} if case.tube else {"rms[RhoW]"}
    rms = {name: float(np.max(abs(x - hg[name])) / x.max()) for name, x in hc.items() if name not in zero and x.max() > 0}
    quiet = {name: float(np.max(abs(x - hg[name]))) for name, x in hc.items() if name not in rms}
    # Leading pressure gradient location on the centerline of the tube or a cross-cut of the wedge.
    if case.tube:
        ids = np.arange(case.nx+1, 2*(case.nx+1))
        axis = 0
    else:
        plane = 0 if case.dim == 2 else (case.nx+1) * (case.ny+1)
        ids = plane + 50 + np.arange(case.ny+1) * (case.nx+1)
        axis = 1
    cut = case.xy[ids, axis]
    def front(f):
        j = int(np.argmax(abs(np.diff(f[ids, 11]))))
        return float((cut[j] + cut[j+1]) / 2)
    profile = np.column_stack((cut, a[ids], b[ids]))
    labels = ["x_m" if case.tube else "y_m"] + [s+"_"+key for s in ("cpu", "gpu") for key in NAMES]
    np.savetxt(out / "profile.csv", profile, delimiter=",", header=",".join(labels), comments="")
    def floats(keys, values):
        return {k: float(v) for k, v in zip(keys, values)}
    return dict(steps=steps, dt=case.dt, cells=len(case.cells), points=len(vol),
                max_absolute=floats(NAMES, difference), max_cpu=floats(NAMES, peak),
                max_relative=floats([NAMES[i] for i in cols], rel), initial=floats(BUDGET, initial),
                balance={side: floats(BUDGET, z) for side, z in worst.items()},
                rms=rms, quiet_rms_abs=quiet, forces=forces, front_m=dict(cpu=front(a), gpu=front(b)),
                final_Y_NO_max=float(b[:, -3].max()), rms_peak={k: float(x.max()) for k, x in hc.items()})


def validate(d):
    check(max(d["max_relative"].values()) < 1.e-9, "Excessive relative field error")
    for name, error in d["max_absolute"].items():
        scale = 1. if name.startswith("Y_") else max(d["max_cpu"][name], 1.e-6)
        check(error <= 1.e-9 * scale + 1.e-10, f"Field mismatch for {name}")
    for side, budget in d["balance"].items():
        check(max(budget.values()) < 1.e-11, f"Conservation failure on {side}")
    check(max(d["rms"].values()) < 1.e-8 and max(d["quiet_rms_abs"].values(), default=0.) < 1.e-10,
          "Residual mismatch")
    check(all(x["max_abs"] < 1.e-10 for x in d["forces"].values()), "Force mismatch")
    if d["steps"] >= 100:
        check(d["front_m"]["cpu"] == d["front_m"]["gpu"], "Pressure front mismatch")
        check(d["final_Y_NO_max"] > 1.e-10, "No measurable nitric oxide production")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "gpu", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", required=True, help="single full GPU UUID")
    parser.add_argument("--pci", required=True, help="expected CUDA PCI bus ID")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--cases", nargs="+", choices=["tube", "wedge", "wedge3d"],
                        default=["tube", "wedge", "wedge3d"])
    args = parser.parse_args()
    check(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.device) and args.steps > 0, "Invalid UUID or step count")
    args.out.mkdir(parents=True)
    result = {"device": args.device, "pci": args.pci}
    for name in args.cases:
        case = Case(name)
        folder = args.out / name
        cpu, gpu = folder / "cpu", folder / "gpu"
        print(name, "running native CPU", flush=True)
        case.run(cpu, args.steps, args.cpu)
        print(name, "running CUDA", flush=True)
        case.run(gpu, args.steps, args.gpu, args.device, args.pci)
        for file in ["mesh.su2"] + (["initial_00000.csv"] if case.tube else []):
            check((cpu / file).read_bytes() == (gpu / file).read_bytes(), f"Input mismatch {file}")
        d = compare(case, cpu, gpu, args.steps, folder)
        result[name] = d
        (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        validate(d)
        print(name, "PASS", d["max_relative"], d["balance"]["gpu"], flush=True)


if __name__ == "__main__":
    main()
