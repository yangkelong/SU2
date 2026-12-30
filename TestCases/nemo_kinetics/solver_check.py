#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Exercise the two AIR-5 kinetics paths in SU2 and compare the resulting fields."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cuda_nemo_regression import MPI, Run, check, compare, fields, launch, tests, validate


def same_fields(old, new):
    files = sorted(p.name for p in old.glob("field*.vtu"))
    check(files and files == sorted(p.name for p in new.glob("field*.vtu")), "Different output times")
    for file in files:
        a = fields(old / file)
        b = fields(new / file)
        check(a.keys() == b.keys(), "Different fields")
        for name in a:
            check(np.array_equal(a[name], b[name]), f"{new}: change in {file}/{name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--baseline", type=Path, help="Optional solver built before adding TABLE_2T")
    ap.add_argument("--mechanism", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--case", required=True, choices=["wedge", "closed2", "closed3"])
    ap.add_argument("--pci", required=True)
    ap.add_argument("--mpiexec", type=Path, help="For MPI_DIRECT across two or more GPUs")
    args = ap.parse_args()
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    buses = [b.lower()[-12:] for b in args.pci.split(",")]
    check(len(set(ids)) == len(ids) == len(buses) == len(set(buses)) and
          all(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", i) for i in ids), "Select distinct UUIDs and PCI addresses")
    check(bool(args.mpiexec) == (len(ids) > 1), "MPI requires multiple devices")
    mpi = MPI(str(args.mpiexec.resolve()), len(ids), "MPI_DIRECT") if args.mpiexec else None
    target = ",".join(ids), ",".join(buses)
    args.out.mkdir(parents=True)
    table = args.mechanism.resolve(strict=True)
    base_name = "flux_ausm" if args.case == "wedge" else f"closed_ns_gg_{args.case[-1]}d"
    orig = next(c for c in tests(False) if c.name == base_name)
    common = dict(orig.options)
    if args.case == "wedge":
        common.update(FREESTREAM_TEMPERATURE=8000., FREESTREAM_TEMPERATURE_VE=2000.,
                      FREESTREAM_PRESSURE=7500., CFL_NUMBER=.01, ITER=10)
    report = dict(devices=ids, pci=buses, binary=sha256(args.binary.read_bytes()).hexdigest(),
                  table=sha256(table.read_bytes()).hexdigest(), results={}, identical=[])
    variants = [("default", args.binary, {}), ("native", args.binary, {"NEMO_KINETICS": "NATIVE"}),
                ("table", args.binary, dict(NEMO_KINETICS="TABLE_2T", NEMO_MECHANISM_FILE=str(table)))]
    if args.baseline:
        variants.append(("baseline", args.baseline, {}))
        report["baseline"] = sha256(args.baseline.read_bytes()).hexdigest()
    if args.case == "wedge":
        variants += [(label+"_frozen", binary, dict(opts, FROZEN_MIXTURE="YES"))
                     for label, binary, opts in variants if label in ("native", "table")]
    for label, binary, diff in variants:
        path = args.out / label
        case = Run(base_name, orig.dim, dict(common, **diff))
        for lane, device in [("cpu", None), ("gpu", target)]:
            log = launch(case, path / lane, binary, device, mpi=mpi)
            expected = label.startswith("table")
            check(("kinetics=TABLE_2T" in log) == expected, "Incorrect reaction table")
            if expected and device:
                check(log.count("[CUDA_NEMO] kinetics=TABLE_2T thermo=SU2_NATIVE reactions=5") >= len(ids),
                      "Device table absent on one or more ranks")
        result = compare(case, path)
        validate(result)
        report["results"][label] = result
        print(label, "field", max(result["fields"].values()), "balance", result["balance"], flush=True)
        reference = {"native": "default", "baseline": "default", "table_frozen": "native_frozen"}.get(label)
        if reference:
            for lane in ("cpu", "gpu"):
                same_fields(args.out / reference / lane, path / lane)
            report["identical"].append([reference, label])
    report["model_delta"] = {}
    for lane in ("cpu", "gpu"):
        a, b = [fields(sorted((args.out / m / lane).glob("field*.vtu"))[-1]) for m in ("default", "table")]
        delta = {k: float(np.max(np.abs(a[k]-b[k]))) for k in a if k.startswith("Density_") or k == "Energy_ve"}
        check(max(v for k, v in delta.items() if k.startswith("Density_")) > 0., "No change in reacting species")
        report["model_delta"][lane] = delta
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("PASS", args.case, report["identical"])


if __name__ == "__main__":
    main()
