#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Fixed-step AIR-5 NEMO tests on a 3D closed box. Compare the complete solver-step time, including step 1."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from cuda_nemo_air5 import check, conserved
from cuda_nemo_regression import Run, fields, history, tests

# (number of vertices, physical time step, number of steps).
CASES = {"smoke": ((17, 13, 11), 2.e-8, 10),
         "long": ((41, 25, 21), 2.e-8, 500),
         "1m": ((125, 100, 80), 2.e-9, 40),
         "10m": ((250, 200, 200), 2.e-9, 40)}
LENGTHS = (.04, .024, .02)
NAMES = ["x", "y", "z"] + [f"Density_{i}" for i in range(5)] + ["Momentum_x", "Momentum_y", "Momentum_z",
                                                                 "Energy", "Energy_ve"]


def write_pulse(path, dims):
    """SU2 binary restart. Stream z planes in global BOX order to bound host memory."""
    nx, ny, nz = dims
    plane = np.zeros((ny, nx, len(NAMES)), dtype="<f8")
    plane[:, :, 0] = LENGTHS[0]*np.arange(nx)/(nx-1)
    plane[:, :, 1] = LENGTHS[1]*np.arange(ny)[:, None]/(ny-1)
    with path.open("xb") as f:
        f.write(struct.pack("<5i", 535532, len(NAMES), math.prod(dims), 8, 0))
        for key in NAMES:
            f.write(struct.pack("33s", key.encode("ascii")))
        for k in range(nz):
            plane[:, :, 2] = LENGTHS[2]*k/(nz-1)
            phase = 381.*plane[:, :, 0] + 183.*plane[:, :, 1] + 111.*plane[:, :, 2]
            for s, y in enumerate((.73, .225, .022, .017, .006)):
                plane[:, :, 3+s] = .05*y*(1.+.08*np.sin(phase+.9*s))
            rho = plane[:, :, 3:8].sum(axis=2)
            plane[:, :, -1] = rho*(5.e5+1.e5*np.cos(phase-.4))
            plane[:, :, -2] = rho*(3.35e6+1.6e5*np.sin(phase+.1)) + plane[:, :, -1]
            plane.tofile(f)


def config(name, steps, cuda):
    dims, dt, _ = CASES[name]
    full = name in ("smoke", "long")
    options = next(c.options for c in tests(False) if c.name == "closed_ns_gg_3d").copy()
    options.pop("MESH_FILENAME")
    options.update(MESH_FORMAT="BOX", MESH_BOX_SIZE=str(dims), MESH_BOX_LENGTH=str(LENGTHS),
                   MARKER_SYM="(x_minus,x_plus,y_minus,y_plus,z_minus,z_plus)",
                   FROZEN_MIXTURE="NO", TIME_STEP=dt, TIME_ITER=steps+1, MAX_TIME=dt*(steps+5),
                   CONV_STARTITER=steps+5, READ_BINARY_RESTART="YES",
                   OUTPUT_WRT_FREQ=max(1, steps//10), OUTPUT_FILES="(PARAVIEW)" if full else "(NONE)")
    if not full:
        options.update(SOLVER="NEMO_EULER")
    if cuda:
        options.update(ENABLE_CUDA="YES", CUDA_FLOW="YES")
    return Run(name, 3, options)


def prepare(path, name, steps, cuda):
    case = config(name, steps, cuda)
    path.mkdir(parents=True, exist_ok=False)
    write_pulse(path / "pulse_00000.dat", CASES[name][0])
    (path / "run.cfg").write_text("".join(f"{k}= {v}\n" for k, v in case.options.items()))
    return case


def run(path, binary, gpu, comm, mpi, threads, pci_expected, cpu_ranks, scheme="explicit"):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SU2_NEMO_", "SU2_CUDA_"))}
    env.update(OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
    cmd = [str(binary.resolve()), "-t", str(threads), "run.cfg"]
    ids = []
    if gpu:
        check(cpu_ranks == 1, "--cpu-ranks applies only to CPU runs")
        ids = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
        check(len(set(ids)) == len(ids) == (2 if comm else 1) and
              all(re.fullmatch("GPU-[0-9a-fA-F-]{36}", i) for i in ids),
              "Set CUDA_VISIBLE_DEVICES to exactly one full GPU UUID, or two UUIDs with --comm")
        env["SU2_CUDA_GPUS"] = "1"
        if comm:
            env["SU2_CUDA_COMM"] = comm
            cmd = [mpi, "-n", "2"] + cmd
    else:
        check(not comm, "--comm requires --gpu")
        env["CUDA_VISIBLE_DEVICES"] = ""
        if cpu_ranks > 1:
            cmd = [mpi, "-n", str(cpu_ranks)] + cmd
    with (path / "solver.log").open("w") as log:
        result = subprocess.run(cmd, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT)
    text = (path / "solver.log").read_text(errors="replace")
    check(result.returncode == 0 and "Exit Success" in text, f"Solver failed, see {path}/solver.log")
    pci = re.findall(r"\[CUDA_NEMO\] PCI=(\S+)", text)
    check(len(set(pci)) == len(ids), f"Incorrect GPU count, see {path}/solver.log")
    if cpu_ranks > 1:
        check("Establishing MPI communication patterns" in text, "Expected an MPI-enabled CPU solver")
    if pci_expected:
        check(set(i.lower() for i in pci) == set(pci_expected.lower().split(",")),
              f"Unexpected device {pci} vs {pci_expected}")
    if gpu:
        check(f"FP64 AUSM {scheme} 3D" in text and "AIR-5 reacting" in text, "Incorrect CUDA backend")
    if comm:
        actual = re.findall(r"\[CUDA_NEMO_MPI\] transport=(\S+) halo=(\d+)", text)
        check(len(actual) >= 2 and all(m == comm and int(n) > 0 for m, n in actual),
              f"Missing {comm} halo traffic in {path}/solver.log")
    return dict(pci=pci, uuid=ids, comm=comm, threads=threads, ranks=len(ids) or cpu_ranks,
                binary=str(binary.resolve()),
                executable_sha256=sha256(binary.read_bytes()).hexdigest())


def initial_hash(folder):
    h = sha256()
    with (folder / "pulse_00000.dat").open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def analyze(path, case, reference=None):
    dims, dt, _ = CASES[case.name]
    hist = history(path, case)
    timing = hist["FlowIterTime(s)"]
    rms = {k: v for k, v in hist.items() if k.startswith("rms[")}
    check(len(rms) == 10 and np.ptp(rms["rms[Rho_0]"]) > 0., "Expected evolving AIR-5 state")
    result = dict(case=case.name, points=math.prod(dims), cells=math.prod(i-1 for i in dims),
                  initial_sha256=initial_hash(path), steps=len(timing), dt=dt, seconds=float(timing.sum()), ms_per_step=float(timing.mean()*1.e3),
                  log_rms={k: [float(v[0]), float(v[-1])] for k, v in rms.items()})
    if reference:
        other = history(reference, case)
        ref_cfg = (reference / "run.cfg").read_text()
        current_cfg = (path / "run.cfg").read_text()
        backend = "ENABLE_CUDA= YES\nCUDA_FLOW= YES\n"
        check(ref_cfg.removesuffix(backend) == current_cfg.removesuffix(backend), "Mismatched case settings")
        check(result["initial_sha256"] == initial_hash(reference), "Mismatched initial states")
        result["reference"] = str(reference.resolve())
        result["speedup"] = float(other["FlowIterTime(s)"].sum()/timing.sum())
        result["rms_error"] = max(float(np.max(abs(10**v-10**other[k]))/max(1., np.max(10**other[k])))
                                  for k, v in rms.items())
        check(result["rms_error"] <= 1.e-9, f"Failed RMS {result['rms_error']}")
    if case.name in ("smoke", "long"):
        result.update(check_fields(path, dims, len(timing), reference))
    return result


def check_fields(path, dims, steps, reference):
    raw = np.fromfile(path / "pulse_00000.dat", dtype="<f8", offset=20+33*len(NAMES)).reshape(-1, len(NAMES))
    weights = []
    for n in dims:
        w = np.ones(n)
        w[[0,-1]] = .5
        weights.append(w)
    volume = np.kron(weights[2], np.kron(weights[1], weights[0])) * math.prod(LENGTHS)/math.prod(i-1 for i in dims)

    def integral(u):
        return np.sum(volume[:, None]*conserved(u)[:, [0,1,2,6]], axis=0, dtype=np.longdouble)

    base = integral(raw[:, 3:])
    files = sorted(path.glob("field*.vtu"))
    freq = max(1, steps//10)
    expected = set(range(freq, steps+1, freq)) | {steps}
    check({f.name for f in files} == {f"field_{i:05d}.vtu" for i in expected},
          "Missing or unexpected output times")
    if reference:
        check([f.name for f in files] == sorted(f.name for f in reference.glob("field*.vtu")),
              "Mismatched output times")
    drift = np.zeros(4)
    field_diff = {}
    for file in files:
        v = fields(file)
        check(np.array_equal(v[""], raw[:, :3]), f"Bad grid ordering {file}")
        state = np.column_stack([*(v[f"Density_{s}"] for s in range(5)), v["Momentum"], v["Energy"], v["Energy_ve"]])
        check(np.all(state[:, :5] >= 0), "Negative partial density")
        drift = np.maximum(drift, abs(integral(state)-base)/base)
        if reference:
            ref = fields(reference / file.name)
            check(v.keys() == ref.keys() and np.array_equal(v[""], ref[""]), "Mismatched output fields or mesh")
            for key in ref:
                if key in ("", "connectivity", "types", "offsets"):
                    continue
                delta = np.max(abs(v[key]-ref[key]))/max(1., np.max(abs(ref[key])))
                field_diff[key] = max(field_diff.get(key, 0.), float(delta))
    check(max(drift) <= 1.e-11, f"Closed-system drift {drift}")
    check(max(field_diff.values(), default=0.) <= 1.e-9, f"Field error {field_diff}")
    return dict(outputs=len(files), drift=dict(zip(("mass", "N", "O", "energy"), map(float, drift))),
                field_error=field_diff, final_T=[float(v["Temperature_tr"].min()), float(v["Temperature_tr"].max())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("path", type=Path, help="New output folder, or an existing run with --recheck")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--solver", type=Path, help="Path to SU2_CFD")
    mode.add_argument("--recheck", action="store_true",
                      help="Analyze completed runs without starting SU2 or overwriting metrics")
    parser.add_argument("--gpu", action="store_true", help="Use GPUs listed by UUID in CUDA_VISIBLE_DEVICES")
    parser.add_argument("--comm", choices=["HOST", "MPI_DIRECT", "NCCL"], help="Use 2 GPUs with an MPI solver")
    parser.add_argument("--mpi", default="mpirun")
    parser.add_argument("--cpu-ranks", type=int, default=1, help="Run CPU solver with MPI")
    parser.add_argument("--threads", type=int, default=1, help="OpenMP threads per rank")
    parser.add_argument("--pci", help="Check PCI bus IDs in solver logs (comma-separated)")
    parser.add_argument("--steps", type=int, help="Override the physical step count")
    parser.add_argument("--reference", type=Path, help="Compare with this completed run")
    args = parser.parse_args()
    steps = CASES[args.case][2] if args.steps is None else args.steps
    check(steps >= 2 and args.threads > 0 and args.cpu_ranks > 0, "Need at least two steps, one rank and one thread per rank")
    if args.recheck:
        case = config(args.case, steps, False)
        expected = "".join(f"{k}= {v}\n" for k, v in case.options.items())
        actual = (args.path / "run.cfg").read_text().removesuffix("ENABLE_CUDA= YES\nCUDA_FLOW= YES\n")
        check(actual == expected, "Saved configuration differs from the requested case")
        check("Exit Success" in (args.path / "solver.log").read_text(errors="replace"), "Solver did not complete")
        print(json.dumps(analyze(args.path, case, args.reference), indent=2))
        return
    case = prepare(args.path, args.case, steps, args.gpu)
    info = run(args.path, args.solver, args.gpu, args.comm, args.mpi, args.threads, args.pci, args.cpu_ranks)
    (args.path / "backend.json").write_text(json.dumps(info, indent=2) + "\n")
    metrics = json.dumps(analyze(args.path, case, args.reference), indent=2)
    (args.path / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
