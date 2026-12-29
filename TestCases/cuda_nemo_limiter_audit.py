#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Diagnose limiter sensitivity in archived NEMO spatial regressions, without running CUDA."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from cuda_nemo_regression import Run, check, compare, fields, launch, limiter_fields, tests, validate


def maxima(reference, other):
    check(reference.keys() == other.keys(), "Field list changed")
    peaks = {}
    for key, cpu in reference.items():
        val = other[key]
        if key in ("", "connectivity", "offsets", "types"):
            check(np.array_equal(cpu, val), "Mesh mismatch")
            continue
        check(cpu.shape == val.shape, f"Shape mismatch for {key}")
        difference = np.abs(cpu - val)
        node = int(np.unravel_index(difference.argmax(), cpu.shape)[0])
        scaled = float(difference.max() / max(1., np.abs(cpu).max()))
        group = "limiter" if key.startswith(("Limiter_", "NEMO_Limiter_")) else "physical"
        if group not in peaks or scaled > peaks[group]["max_scaled"]:
            peaks[group] = dict(field=key, node=node, max_scaled=scaled)
    return peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Run directory from --spatial")
    parser.add_argument("--out", required=True, type=Path, help="New CPU output directory")
    parser.add_argument("--binary", required=True, type=Path, help="Same solver as the original regression")
    args = parser.parse_args()
    report = json.loads((args.archive / "summary.json").read_text())
    check(sha256(args.binary.read_bytes()).hexdigest() == report["binary_hash"], "Changed binary")
    check(report["ranks"] == 1, "Single-rank archive required")
    args.out.mkdir(parents=True)
    records = {}
    for case in tests(False, spatial=True):
        if not case.name.startswith(("limiter_", "pulse_limiter_")):
            continue
        path = args.archive / case.name
        if not path.exists():
            continue
        result = compare(case, path)
        cpu = fields(path / "cpu" / "field.vtu")
        record = dict(gpu=maxima(cpu, fields(path / "gpu" / "field.vtu")))
        # Check all non-limiter metrics independently, even if an earlier coefficient failed.
        physical = {k: v for k, v in result["fields"].items() if not k.startswith(("Limiter_", "NEMO_Limiter_"))}
        validate(dict(result, fields=physical))
        record["above_tolerance"] = {k: v for k, v in result["fields"].items() if v > case.tol}
        if case.name.startswith("limiter_"):
            for label, direction in (("up", math.inf), ("down", -math.inf)):
                pressure = float(np.nextafter(case.options["FREESTREAM_PRESSURE"], direction))
                variant = Run(case.name, case.dim, dict(case.options, FREESTREAM_PRESSURE=pressure), case.tol)
                lane = args.out / case.name / label
                launch(variant, lane, args.binary, None)
                perturbed = fields(lane / "field.vtu")
                limiter_fields(case, perturbed)
                record[label] = dict(pressure=pressure, **maxima(cpu, perturbed))
        records[case.name] = record
        print(case.name, "strict field mismatches", len(record["above_tolerance"]))
    check(records, "No completed limiter cases found")
    (args.out / "sensitivity.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
