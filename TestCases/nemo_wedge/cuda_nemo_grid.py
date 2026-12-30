#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Self-similar AIR-5 compression wedge grid family. See GPU_AIR5_Grid.md."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from cuda_nemo_air5 import check, state, WEDGE
from cuda_nemo_steady import SteadyCase, read_history


class RefinedWedge(SteadyCase):
    """Same physical compression corner and far field as the P4/P4.1 wedge."""
    def __init__(self, dim, nx, lane, nz=None, schedule="scaled", regularize_limiter=False):
        self.regularize_limiter = regularize_limiter
        super().__init__("wedge" if dim == 2 else "wedge3d")
        check(nx >= 5 and nx % 5 == 0 and dim in (2, 3), "The corner must be a grid vertex")
        self.lane, self.nx, self.ny = lane, nx, 2*nx//5
        self.nz = 0 if dim == 2 else (nz or nx//30)
        check(dim == 2 or self.nz > 0, "Set nz for a 3D mesh")
        factor = nx / 60.
        self.steps = max(360, round(440*factor))
        self.start = self.freeze = round(140*factor)
        self.length = round(45*factor)
        self.output_every = 10
        if schedule == "fixed":
            self.start = self.freeze = 140
            self.length = 45
        elif schedule != "scaled":
            raise ValueError(schedule)
        x = np.arange(nx + 1) * (.060/nx)
        wall = np.maximum(x - .012, 0.) * math.tan(math.radians(10))
        y = np.linspace(wall, np.full_like(x, .028), self.ny+1)
        xy = np.column_stack((np.tile(x, self.ny+1), y.ravel()))
        m = len(xy)
        ids = np.arange(m).reshape(self.ny+1, nx+1)
        self.bounds = {"wall": ids[0], "exit": ids[:, -1], "top": ids[-1, ::-1], "inlet": ids[::-1, 0]}
        self.faces = {tag: np.column_stack((v[:-1],v[1:])) for tag,v in self.bounds.items()}
        k = ids[:-1, :-1].ravel()
        cells = np.column_stack((k, k+1, k+nx+2, k+nx+1))
        self.xy, self.cells = xy, cells
        if dim == 3:
            nz = self.nz
            self.xy = np.column_stack((np.tile(xy, (nz+1, 1)), np.repeat(np.linspace(0., .002, nz+1), m)))
            for tag, edges in self.faces.items():
                side = np.column_stack((edges, edges[:, ::-1]+m))
                self.faces[tag] = np.vstack([side+j*m for j in range(nz)])
            self.faces["front"] = cells[:, ::-1]
            self.faces["back"] = cells + nz*m
            hexa = np.column_stack((cells, cells+m))
            self.cells = np.vstack([hexa+j*m for j in range(nz)])
        self.u0 = np.tile(state(*WEDGE), (len(self.xy), 1))

    def write(self, path, steps, device):
        super().write(path, steps, device)
        f = path / "run.cfg"
        if self.lane != "stock":
            with f.open("a") as fp:
                fp.write("NEMO_MUSCL_POSITIVITY= YES\n")
                if self.regularize_limiter:
                    fp.write("NEMO_LIMITER_REGULARIZATION= YES\n")

    def execute(self, path, binary, device, pci, timeout=None):
        self.write(path, self.steps, device)
        cmd = [str(binary.resolve())]+(["-t", "1"] if device else [])+["run.cfg"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "", OMP_NUM_THREADS="1",
                   SU2_CUDA_GPUS="1", SU2_NEMO_LINEAR_REPORT="1", SU2_CUDA_LU_SGS="LEVEL")
        print(path, "cells", len(self.cells), "points", len(self.xy), "steps", self.steps, flush=True)
        with (path / "solver.log").open("w") as log:
            subprocess.run(cmd, cwd=path, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
        text = (path / "solver.log").read_text()
        check("Exit Success" in text, f"Failed {path}")
        if device:
            check(f"pci={pci.lower()} air-5 reacting nodes={len(self.xy)}" in text.lower()
                  and "FGMRES LU_SGS LEVEL" in text, "Wrong GPU")
        else:
            check("[CUDA_NEMO]" not in text, "Wrong CPU backend")
        r = read_history(path)["rms[Rho_0]"]
        check(len(r) == self.steps, "Stopped early")
        print(path, "drop", r[0]-r[-1], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lane", choices=["cpu", "stock", "gpu"], required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meshes", nargs="+", required=True, help="dim:nx[:nz]")
    ap.add_argument("--schedule", default="scaled", choices=["scaled", "fixed"])
    ap.add_argument("--device")
    ap.add_argument("--pci")
    args = ap.parse_args()
    if args.lane == "gpu":
        check(args.pci and re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.device or ""), "Specify one UUID and PCI bus id")
    else:
        check(not args.device, "CPU job cannot use a device")
    for mesh in args.meshes:
        dim, nx, *z = map(int, mesh.split(":"))
        case = RefinedWedge(dim, nx, args.lane, *z, schedule=args.schedule)
        key = f"{dim}d_{nx}" + (f"_z{case.nz}" if z else "")
        case.execute(args.out / args.schedule / key / args.lane, args.binary, args.device, args.pci)


if __name__ == "__main__":
    main()
