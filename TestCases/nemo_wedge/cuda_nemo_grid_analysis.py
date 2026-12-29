#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""AIR-5 wedge refinement, shock and positivity diagnostics. See Docs/GPU_AIR5_Grid.md."""
import argparse
import csv
import re
from pathlib import Path
import numpy as np

from cuda_nemo_grid import RefinedWedge, read_history
from cuda_nemo_air5 import (BUDGET, check, read_field, geometry, gas, conserved, external_flux)
from cuda_nemo_steady import diagnostics, exterior_states

X0 = 42.0  # mm
SLOPE = np.tan(np.deg2rad(10.0))
Y0 = 30*SLOPE + (28 - 30*SLOPE)/3
PINF = 20000.0


def trapezoid(n):
    w = np.ones(n+1)
    if n:
        w[[0, -1]] = .5
    return w


def planes(c, p):
    return p.reshape(c.nz+1, c.ny+1, c.nx+1)


def profile(c, p, x=X0):
    """Interpolate linearly in xi and z to the central section, then in eta."""
    v = planes(c, p)
    mid = .5 * (v[c.nz//2] + v[(c.nz+1)//2])
    i, a = divmod(x*c.nx/60, 1)
    i = int(i)
    return np.linspace(max(x-12., 0.)*SLOPE, 28., c.ny+1), (1-a)*mid[:, i]+a*mid[:, i+1]


def crossing(y, p, level=35000.):
    idx = np.flatnonzero((p[:-1] >= level) & (p[1:] < level))
    if not len(idx):
        return np.nan, 0
    i = idx[np.argmax(p[idx]-p[idx+1])]
    return y[i] + (y[i+1]-y[i])*(p[i]-level)/(p[i]-p[i+1]), len(idx)


def shock(c, p):
    x = np.arange(30, 55, 2)
    profiles = [profile(c, p, s) for s in x]
    metrics = {}
    for level in (32, 35, 38):
        z, count = np.array([crossing(y, values, level*1000) for y, values in profiles]).T
        metrics[f"beta{level}"] = np.rad2deg(np.arctan(np.dot(x-12, z)/np.dot(x-12, x-12)))
        metrics[f"multi{level}"] = np.sum(count != 1)
        if level == 35:
            metrics.update({f"y{i}": j for i, j in zip(x, z)})
    y, q = profile(c, p)
    metrics["thickness"] = crossing(y, q, 25400.)[0] - crossing(y, q, 41600.)[0]
    metrics["probe"] = np.interp(Y0, y, q)
    return metrics


def smooth(c, a, rk):
    # Aligned rectangle upstream of the corner. Exclude non-integral endpoint indices.
    if c.nx % 30 or (len(rk)-1) % c.nx:
        return {}
    j, i = c.ny//3, c.nx//15
    sl = np.s_[:, j:2*j+1, i:c.nx//6+1, :]
    u = a[:, 10:14].reshape(c.nz+1, c.ny+1, c.nx+1, 4)[sl]
    ref = rk[::(len(rk)-1)//c.nx][i:c.nx//6+1, 1:5]
    w = (trapezoid(c.nz)[:, None, None]*trapezoid(j)[None, :, None]*
         trapezoid(c.nx//6-i)[None, None, :])
    mean = (abs(u/ref-1)*w[..., None]).sum(axis=(0, 1, 2))/w.sum()
    return dict(zip(("smooth_rho", "smooth_P", "smooth_T", "smooth_Tve"), mean))


def steady_net(c, normals, u):
    ext = exterior_states(c)
    inlet = ext["inlet"]
    p, velocity, _ = gas(inlet)
    speed = velocity[0, 0]
    scale = conserved(inlet)[0]
    scale[3:6] = scale[0]*speed
    scale[-1] += p[0]
    scale *= speed * abs(normals["inlet"][1][:, 0].sum())
    return external_flux(c, normals, u, ext) / scale


def measure(c, path, u, normals, rk, snapshot=False):
    r = read_history(path)
    if snapshot:
        r = {k: v[:c.steps] for k, v in r.items()}
    drop = r["rms[Rho_0]"][0] - r["rms[Rho_0]"]
    check(len(drop) == c.steps, f"Incomplete {path}")
    net = steady_net(c, normals, u)
    p = u[:, 11]
    ok = drop[-20:].min() >= 6 and abs(net).max() < 1e-7
    row = dict(dim=c.dim, nx=c.nx, ny=c.ny, nz=c.nz, cells=len(c.cells), nodes=len(u),
               steps=c.steps, drop=drop[-1], last20=drop[-20:].min(), CD=r["CD"][-1],
               CD_range=np.ptp(r["CD"][-100:]), steady=int(ok), net=abs(net).max(),
               span_P=np.ptp(planes(c, p), axis=0).max()/PINF,
               **dict(zip(BUDGET, net)), **shock(c, p), **smooth(c, u, rk))
    planes_p = planes(c, p)
    row["span_mean"] = (np.ptp(planes_p, axis=0)/planes_p.mean(axis=0)).mean()
    row["symmetry"] = abs(planes_p/planes_p[::-1]-1).max()
    row["W_max"] = abs(u[:, 16]).max()
    if path.name != "stock":
        pattern = r"\[NEMO_POSITIVITY\] limited=(\d+) invalid=(\d+) fallback=(\d+)"
        stats = np.array(re.findall(pattern, (path/"solver.log").read_text()), dtype=int)
        if snapshot:
            stats = stats[:c.steps]
        check(len(stats) == c.steps, "Incomplete positivity history")
        row.update(limited=stats[-1, 0], invalid=stats[:, 1].sum(), downgraded=stats[:, 2].sum())
    if path.name == "gpu":
        if snapshot:
            text = (path/"solver.log").read_text()
            check("FGMRES LU_SGS LEVEL" in text, "Wrong GPU backend")
            pattern = r"\[CUDA_NEMO_LINEAR\] it=(\d+) estimate=(\S+) true=(\S+) relaxed=(\d+) clipped=(\d+)"
            linear = np.array(re.findall(pattern, text)[:c.steps], dtype=float)
            check(len(linear) == c.steps and np.isfinite(linear).all(), "Incomplete linear history")
            row.update(max_true=linear[:, 2].max(), missed=(linear[:, 2] > 1.e-10).sum(),
                       fallback=row["downgraded"], clipped=int(linear[:, 4].sum()))
            return row
        space, linear = diagnostics(path, c, c.steps)
        row.update(max_true=linear[:, 2].max(), missed=(linear[:, 2] > 1.e-10).sum(),
                   fallback=int(space[:, 3].sum()), clipped=int(linear[:, 4].sum()))
    if path.name == "stock":
        snaps = sorted(v for v in path.glob("field_*.vtu") if int(v.stem[6:]) < c.steps)[-11:]
        probe = [shock(c, read_field(v, c)[:, 11]) for v in snaps]
        for var in ("y42", "probe"):
            row[var+"_range"] = np.ptp([m[var] for m in probe])
    return row


def compare(c, vol, a, b):
    error = b[:, 11]/a[:, 11] - 1
    i = np.argmax(abs(error))
    y, pa = profile(c, a[:, 11])
    _, pb = profile(c, b[:, 11])
    offset = crossing(y, pb)[0] - crossing(y, pa)[0]
    return dict(P_max=abs(error[i]), P_mean=np.average(abs(error), weights=vol),
                P_median=np.median(abs(error)), x_mm=c.xy[i, 0]*1000, y_mm=c.xy[i, 1]*1000,
                z_mm=c.xy[i, 2]*1000 if c.dim == 3 else 0, Pa=a[i, 11], Pb=b[i, 11],
                probe_a=np.interp(Y0, y, pa), probe_b=np.interp(Y0, y, pb),
                probe_b_shifted=np.interp(Y0+offset, y, pb), dy=offset,
                speed=abs(b[:, 14:17]-a[:, 14:17]).max(), fraction10=np.mean(abs(error) > .1),
                thermo=abs(b[:, 8:14]/a[:, 8:14]-1).max(), Y=abs(b[:, 18:]-a[:, 18:]).max())

def causal(c, folder, a, b):
    n = c.steps
    ids = np.fromfile(folder/"record/order.bin", np.uint64)
    f, g = [np.fromfile(folder/j/"events.bin", np.uint8).reshape(n, -1) for j in ("record", "replay")]
    check(np.array_equal(ids, np.fromfile(folder/"replay/order.bin", np.uint64)), "Trace edge order")
    check(np.array_equal(f & 64, g & 64), "Replay mask")
    check(np.array_equal((f & 32) > 0, (f & 31) > 0), "Additional failures unrelated to negativity")
    t, r = [read_field(folder/j/"field.vtu", c) for j in ("record", "replay")]
    i = abs(b[:, 11]/a[:, 11]-1).argmax()
    switched = np.count_nonzero(np.diff(f[-101:] & 64, axis=0), axis=1)
    row = dict(raw=np.count_nonzero(f & 32), degraded=np.count_nonzero(f & 64),
               final=np.count_nonzero(f[-1] & 64), switched_mean=switched.mean(),
               switched_steps=np.count_nonzero(switched), peak_count=np.count_nonzero(f[:, ids == i] & 64),
               trace_error=abs(t[:, 11]/a[:, 11]-1).max(), replay_error=abs(r[:, 11]/a[:, 11]-1).max(),
               replay_peak=r[i, 11])
    for k, species in enumerate(("N2", "O2", "NO", "N", "O")):
        row["negative_"+species] = np.count_nonzero(f & (1 << k))
    hold = folder/"held/replay"
    if hold.exists():
        h = read_history(hold)["rms[Rho_0]"]
        held = np.fromfile(hold/"events.bin", np.uint8).reshape(n, -1)
        target = f.copy()
        target[n//2:] = target[n//2-1]
        check(np.array_equal(target & 64, held & 64), "Held mask")
        row.update(held_drop=h[0]-h[-1], held_peak=read_field(hold/"field.vtu", c)[i, 11])
    return row


def common_grid(c, p, fine):
    from scipy.interpolate import RegularGridInterpolator

    def axes(mesh):
        return tuple(np.linspace(0, 1, i+1) for i in (mesh.nz, mesh.ny, mesh.nx) if i)
    if c is fine:
        return p
    grid = axes(c)
    interp = RegularGridInterpolator(grid, p.reshape(tuple(map(len, grid))))
    return interp(np.stack(np.meshgrid(*axes(fine), indexing="ij"), axis=-1)).ravel()



def integrated_norms(c, values, degree):
    """Gauss integration of differences of nested piecewise multilinear fields."""
    u = planes(c, values/PINF)
    rule = np.polynomial.legendre.leggauss(degree)
    nodes = list(zip(.5*(rule[0]+1), .5*rule[1]))
    height = .028-SLOPE*np.maximum(0., np.linspace(0., .06, c.nx+1)-.012)
    integral1 = integral2 = 0.
    for sx, wx in nodes:
        px = (1-sx)*u[:, :, :-1]+sx*u[:, :, 1:]
        jac = (1-sx)*height[:-1]+sx*height[1:]
        for sy, wy in nodes:
            py = (1-sy)*px[:, :-1, :]+sy*px[:, 1:, :]
            for sz, wz in (nodes if c.nz else [(0., 1.)]):
                p = (1-sz)*py[:-1]+sz*py[1:] if c.nz else py
                integral1 += wx*wy*wz*np.mean(abs(p)*jac)
                integral2 += wx*wy*wz*np.mean(p**2*jac)
    volume = (.5*(height[1:]+height[:-1])).mean()
    return integral1/volume, np.sqrt(integral2/volume)

def orders(triplet):
    meshes, pressures, data = zip(*triplet)
    fine = meshes[-1]
    check(all(g.nz*k == fine.nz for g, k in zip(meshes, (4, 2, 1))), "Non-nested span")
    p0, p1, p2 = [common_grid(c, p, fine) for c, p in zip(meshes, pressures)]
    weight = (trapezoid(fine.nz)[:, None, None]*trapezoid(fine.ny)[None, :, None]*
              trapezoid(fine.nx)[None, None, :]).ravel()
    weight *= .028 - np.maximum(0., fine.xy[:, 0]-.012)*SLOPE
    row = dict(dim=fine.dim, nx=meshes[0].nx, end=fine.nx)
    row["order_trap"] = np.log2(np.dot(weight, abs(p0-p1))/np.dot(weight, abs(p1-p2)))
    for degree in (3, 5):
        norms = [integrated_norms(fine, dp, degree) for dp in (p0-p1, p1-p2)]
        if degree == 3:
            row["order_GL3"] = np.log2(norms[0][0]/norms[1][0])
        else:
            for k, (e, f) in enumerate(zip(*norms), 1):
                row.update({f"L{k}_coarse": e, f"L{k}_fine": f, f"order_L{k}": np.log2(e/f)})
    # Quadrature cross-check on the nodes shared by all three meshes.
    a = meshes[0]
    w = (trapezoid(a.nz)[:, None, None]*trapezoid(a.ny)[None, :, None]*
         trapezoid(a.nx)[None, None, :]).ravel()
    w *= .028 - np.maximum(0., a.xy[:, 0]-.012)*SLOPE
    q0, q1, q2 = [planes(c, p)[::s, ::s, ::s].ravel()
                  for c, p, s in zip(meshes, pressures, (1, 2, 4))]
    row["order_shared"] = np.log2(np.dot(w, abs(q0-q1))/np.dot(w, abs(q1-q2)))
    for key in ("CD", "y42", "beta35", "thickness"):
        d, e = np.diff([r[key] for r in data])
        row["order_"+key] = np.log2(d/e) if d*e > 0 and abs(e) < abs(d) else np.nan
    return row


def save(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            cols = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def snapshots(root):
    with (root/"snapshots.csv").open() as f:
        return {(r["name"], r["lane"]): (root/r["source"], int(r["step"])) for r in csv.DictReader(f)}


def analyze(root, partial=False, use_snapshots=False):
    manifest = snapshots(root) if use_snapshots else {}
    rk, test = [np.loadtxt(root/f"rk{n}.csv", delimiter=",", skiprows=1) for n in (2880, 1440)]
    check(abs(test[:, 1:5]/rk[::2, 1:5]-1).max() < 1e-11, "RK step halving check")
    summary, errors, locations, curve, traces, rates = [], [], [], [], [], []
    grids = {}
    for kind in ("scaled", "fixed"):
        if kind == "scaled":
            for (name, lane), (q, step) in manifest.items():
                check((root/"scaled"/name).exists() and q.is_dir(), f"Unknown snapshot {name}/{lane}")
        for path in sorted((root/kind).glob("*d_*")):
            dim, nx, *nz = map(int, path.name.replace("d_", "_").replace("_z", "_").split("_"))
            c = RefinedWedge(dim, nx, "cpu", *nz, schedule=kind)
            vol, normals = geometry(c)
            fields, cfg, mesh = {}, None, None
            planned = c.steps
            for lane in ("stock", "cpu", "gpu"):
                entry = manifest.get((path.name, lane)) if kind == "scaled" else None
                if entry and lane != "gpu" and (path.name, "gpu") not in manifest:
                    # Compare separately to the same transient GPU iteration.
                    continue
                q, step = entry or (path/lane, planned)
                if not entry and (not (q/"solver.log").exists() or "Exit Success" not in (q/"solver.log").read_text()):
                    check(partial or not q.exists(), f"Incomplete {q}")
                    continue
                check(q.name == lane and 20 <= step <= planned, "Snapshot label or step")
                check(not fields or step == c.steps, "Unequal comparison steps")
                c.steps = step
                raw = (q/"mesh.su2").read_bytes()
                check(mesh is None or raw == mesh, f"Mesh mismatch in {q}")
                mesh = raw
                run = (q/"run.cfg").read_text()
                check(("NEMO_MUSCL_POSITIVITY= YES" in run) == (lane != "stock"), "Unexpected limiter")
                clean = run.replace("ENABLE_CUDA= YES\nCUDA_FLOW= YES\n", "").replace("NEMO_MUSCL_POSITIVITY= YES\n", "")
                check(cfg is None or cfg == clean, "Unequal run settings")
                cfg = clean
                u = fields[lane] = read_field(q/(f"field_{step-1:06d}.vtu" if entry else "field.vtu"), c)
                row = measure(c, q, u, normals, rk, bool(entry))
                row.update(kind=kind, name=path.name, lane=lane, snapshot=int(bool(entry)), source=q.relative_to(root))
                summary.append(row)
                key = dict(kind=kind, name=path.name, lane=lane)
                for y, p in zip(*profile(c, u[:, 11])):
                    locations.append(dict(**key, y=y, P=p))
                drop = read_history(q)["rms[Rho_0]"][:step]
                for j, v in enumerate(drop[0]-drop, 1):
                    curve.append(dict(**key, step=j, drop=v))
                if kind == "scaled" and not nz and row["steady"] and lane != "stock":
                    grids[dim, lane, nx] = c, u[:, 11].copy(), row
            for a, b in (("stock", "cpu"), ("cpu", "gpu"), ("stock", "gpu")):
                if a in fields and b in fields:
                    errors.append(dict(kind=kind, name=path.name, pair=a+"_"+b,
                                       **compare(c, vol, fields[a], fields[b])))
            if kind == "scaled" and (path.name, "cpu") in manifest and (path.name, "gpu") not in manifest:
                group = [manifest[path.name, lane] for lane in ("stock", "cpu")]
                check(group[0][1] == group[1][1], "Unequal CPU steps")
                c.steps = group[0][1]
                transient = {}
                for lane, q in zip(("stock", "cpu", "gpu"), (group[0][0], group[1][0], path/"gpu")):
                    check((q/"mesh.su2").read_bytes() == mesh, "Transient mesh mismatch")
                    settings = (q/"run.cfg").read_text().replace("ENABLE_CUDA= YES\nCUDA_FLOW= YES\n", "")
                    check(settings.replace("NEMO_MUSCL_POSITIVITY= YES\n", "") == cfg, "Transient config mismatch")
                    v = read_field(q/f"field_{c.steps-1:06d}.vtu", c)
                    transient[lane] = v
                    row = measure(c, q, v, normals, rk, True)
                    summary.append(dict(**row, kind="transient", name=path.name, lane=lane, snapshot=1,
                                        source=q.relative_to(root)))
                for a, b in (("stock", "cpu"), ("cpu", "gpu"), ("stock", "gpu")):
                    errors.append(dict(kind="transient", name=path.name, pair=a+"_"+b,
                                       **compare(c, vol, transient[a], transient[b])))
            cause = root/"cause"/path.name
            if kind == "scaled" and (cause/"replay/field.vtu").exists() and "stock" in fields and "cpu" in fields:
                traces.append(dict(name=path.name, **causal(c, cause, fields["stock"], fields["cpu"])))
    for (dim, lane, nx), (_, _, row) in sorted(grids.items()):
        if (dim, lane, 2*nx) in grids:
            finer = grids[dim, lane, 2*nx][-1]
            for key in ("smooth_P", "smooth_T", "smooth_Tve", "smooth_rho"):
                if key in row:
                    finer["order_"+key] = np.log2(row[key]/finer[key])
        if (dim, lane, 4*nx) in grids and (dim, lane, 2*nx) in grids:
            rates.append(dict(lane=lane, **orders([grids[dim, lane, j*nx] for j in (1, 2, 4)])))
    if not partial:
        check(summary and rates, "No completed grid triplet")
        for row in summary:
            if row["kind"] != "transient" and row["lane"] != "stock":
                check(row["steady"] and not row["invalid"], f"Unsteady/invalid state in {row['name']}")
            if row["lane"] == "gpu":
                check(not row["clipped"] and not row["missed"], f"GPU linear/clip check in {row['name']}")
        for row in errors:
            if row["pair"] == "cpu_gpu":
                check(row["thermo"] < 1e-7 and row["speed"] < 1e-4 and row["Y"] < 1e-8,
                      f"CPU/GPU mismatch in {row['name']}")
    for name, rows in (("metrics", summary), ("pairs", errors), ("profiles", locations),
                       ("residuals", curve), ("cause", traces), ("orders", rates)):
        save(root/(name+".csv"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--snapshots", action="store_true", help="Explicit saved iterations from snapshots.csv")
    args = ap.parse_args()
    analyze(args.root, args.partial, args.snapshots)
