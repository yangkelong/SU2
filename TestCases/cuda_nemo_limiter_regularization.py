#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare the default and scale-regularized NEMO limiter using unchanged spatial tolerances.

The legacy raw coefficients are diagnostic. Failure of a legacy physical metric,
or any regularized coefficient or physical metric, fails the run.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from cuda_nemo_regression import Run, check, compare, fields, launch, tests, validate


def samples():
    names = {"limiter_" + x for x in ("venkatakrishnan", "barth_jespersen", "nishikawa_r3",
                                      "nishikawa_r4", "nishikawa_r5", "three_dimensional")}
    cases = [c for c in tests(False, spatial=True) if c.name.removeprefix("pulse_") in names]
    check(len(cases) == 2 * len(names), "Missing constant or pulsed test case")
    return cases


def field_differences(a, b):
    check(a.keys() == b.keys(), "Field set changed")
    result = {}
    for key, ref in a.items():
        if key in ("", "connectivity", "offsets", "types"):
            check(np.array_equal(ref, b[key]), "Mesh changed")
        else:
            result[key] = float(np.max(np.abs(ref-b[key])) / max(1., np.max(np.abs(ref))))
    return result


def run_case(binary, target, folder, case):
    regularized = Run(case.name, case.dim, dict(case.options, NEMO_LIMITER_REGULARIZATION="YES"), case.tol)
    results = {}
    for tag, sample in (("legacy", case), ("regularized", regularized)):
        lane = folder / tag
        launch(sample, lane / "cpu", binary, None)
        launch(sample, lane / "gpu", binary, target)
        result = compare(sample, lane)
        coeff = {k: v for k, v in result["fields"].items() if "Limiter_" in k}
        physical = {k: v for k, v in result["fields"].items() if k not in coeff}
        check("NEMO_Limiter_Min" in coeff, "Missing primitive limiter output")
        result["coefficient_max"] = max(coeff.values())
        result["coefficient_failures"] = {k: v for k, v in coeff.items() if v > case.tol}
        result["physical_max"] = max(physical.values())
        results[tag] = result

    # Measure the change of method separately from CPU/GPU agreement.
    for name in ("cpu", "gpu"):
        old, new = [fields(folder / t / name / "field.vtu") for t in ("legacy", "regularized")]
        results["effect_" + name] = field_differences(old, new)
    (folder / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    validate(dict(results["legacy"], fields={k: v for k, v in results["legacy"]["fields"].items()
                                             if "Limiter_" not in k}))
    validate(results["regularized"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True, help="One physical GPU UUID")
    parser.add_argument("--pci", required=True, help="PCI bus ID printed by CUDA, e.g. 0000:ab:00.0")
    args = parser.parse_args()
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", args.device):
        parser.error("Pass one complete GPU UUID")
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", args.pci.lower()):
        parser.error("Pass one CUDA PCI bus ID")
    args.out.mkdir(parents=True)
    report = dict(binary=sha256(args.binary.read_bytes()).hexdigest(), device=args.device, pci=args.pci, cases={})
    for case in samples():
        result = run_case(args.binary, (args.device, args.pci.lower()), args.out / case.name, case)
        report["cases"][case.name] = result
        old, new = result["legacy"], result["regularized"]
        print(f"{case.name}: coefficients {old['coefficient_max']:.4g} -> {new['coefficient_max']:.4g}, "
              f"regularized physical fields {new['physical_max']:.4g}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
