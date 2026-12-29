#!/usr/bin/env python3
"""Build and run the cuBQL host regressions with an existing CPU-only MPI Meson build."""
# Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
# SPDX-License-Identifier: LGPL-2.1-or-later

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Built CPU-only MPI tree (Meson/Ninja, GCC or Clang)")
    parser.add_argument("cubql", type=Path, help="Checkout containing cuBQL/bvh.h")
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--ninja", default="ninja")
    opt = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = opt.build.resolve()
    headers = opt.cubql.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", MPIR_CVAR_ENABLE_GPU="0",
                      OMP_NUM_THREADS="2", UCX_TLS="self,sm,tcp")
    options = {v["name"]: v["value"] for v in json.loads((build / "meson-info/intro-buildoptions.json").read_text())}
    if options.get("enable-cuda") is not False or not (headers / "cuBQL/bvh.h").is_file():
        parser.error("Require a CPU-only build and a cuBQL checkout")

    # Use the same SU2 configuration, compilation flags and MPI dependencies as the original ADT.
    db = json.loads((build / "compile_commands.json").read_text())
    compile_cmd = shlex.split(next(row["command"] for row in db if row["file"].endswith("/CADTElemClass.cpp")))
    commands = subprocess.check_output([opt.ninja, "-t", "commands", "SU2_CFD/src/SU2_CFD"], cwd=build, text=True)
    link_cmd = shlex.split(commands.splitlines()[-1])
    if "-MD" not in compile_cmd or not any(flag.startswith("-DHAVE_MPI") for flag in compile_cmd):
        parser.error("Expected a GCC-compatible Meson MPI compile command")
    flags = compile_cmd[:compile_cmd.index("-MD")] + ["-I" + str(headers)]
    output = link_cmd.index("-o") + 1
    entry = next(i for i, arg in enumerate(link_cmd) if arg.endswith("/SU2_CFD.cpp.o"))
    with tempfile.TemporaryDirectory(prefix="su2-wall-") as work:
        tmp = Path(work)

        def compile_object(source):
            target = tmp / (source.name + ".o")
            subprocess.run(flags + ["-c", source, "-o", target], cwd=build, check=True)
            return target

        def link(name, objects):
            args = link_cmd.copy()
            args[output] = tmp / name
            args[entry:entry + 1] = objects
            subprocess.run(args, cwd=build, check=True)
            return tmp / name

        tests = root / "TestCases"
        query = compile_object(tests / "cubql_wall_cpu_query.cpp")
        adt = link("adt", [query, compile_object(tests / "cubql_wall_cpu_test.cpp")])
        mpi = link("mpi", [query, compile_object(tests / "cubql_wall_mpi_test.cpp"),
                           compile_object(root / "Common/src/geometry/wall_host.cpp")])
        cfg = (root / "QuickStart/rans_sst_box_cuda.cfg").read_text()
        (tmp / "run.cfg").write_text(cfg.replace("ENABLE_CUDA= YES", "ENABLE_CUDA= NO")
                                     .replace("CUDA_FLOW= YES", "CUDA_FLOW= NO"))
        subprocess.run([adt], cwd=tmp, check=True, timeout=90)
        for ranks in (2, 3, 4):
            subprocess.run([opt.mpiexec, "-n", str(ranks), mpi, "run.cfg"], cwd=tmp, check=True, timeout=90)


if __name__ == "__main__":
    main()
