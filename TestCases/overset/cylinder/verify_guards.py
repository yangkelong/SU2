#!/usr/bin/env python3
"""Check output collisions and first-order MSW hole isolation on disposable cylinder inputs."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from verify import audit_mesh, read_assembly, read_mesh, require


HERE = Path(__file__).resolve().parent


def check(args, work):
    subprocess.run([sys.executable, str(HERE / "generate_mesh.py")], cwd=work, check=True)
    base = (HERE / "euler.cfg").read_text().replace("ITER= 20\n", "ITER= 1\n")
    command = [str(args.binary.resolve(strict=True)), "case.cfg"]
    if args.np > 1:
        command = [args.mpiexec, "-n", str(args.np)] + command

    def run(name, output, extra="", method="ROE", reject=None):
        folder = work / name
        folder.mkdir()
        shutil.copyfile(work / "mesh.su2", folder / "mesh.su2")
        cfg = base.replace("assembled.dci", output).replace("CONV_NUM_METHOD_FLOW= ROE",
                                                            "CONV_NUM_METHOD_FLOW= " + method)
        if name == "hardlink":
            os.link(folder / "mesh.su2", folder / "other")
        if name == "symlink":
            (folder / "other").symlink_to("mesh.su2")
        if name == "restart":
            cfg = cfg.replace("RESTART_SOL= NO", "RESTART_SOL= YES").replace(
                "SOLUTION_FILENAME= restart_euler", "SOLUTION_FILENAME= input")
            shutil.copyfile(work / "auto/restart_euler.dat", folder / "input.dat")
        if name == "dci":
            shutil.copyfile(work / "auto/assembled.dci", folder / "input.dci")
        (folder / "case.cfg").write_text(cfg + "\n" + extra + "\n")

        def hashes():
            return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in folder.iterdir() if p.name != "solver.log"}

        if reject == "output":
            (folder / "history_euler.csv").write_text("previous history\n")
            before = hashes()
        with (folder / "solver.log").open("w") as log:
            result = subprocess.run(command, cwd=folder, env=dict(os.environ, OMP_NUM_THREADS="1"), timeout=90,
                                    stdout=log, stderr=subprocess.STDOUT)
        text = (folder / "solver.log").read_text()
        if reject:
            require(result.returncode and "Overset DCI:" in text and reject in text, text[-1200:])
            if reject == "output":
                require(before == hashes(), f"Files changed before rejecting {name}")
        else:
            require(not result.returncode and "OVERSET_DCI_VERIFY PASS" in text, text[-1200:])
        print("PASS", name, flush=True)

    run("auto", "assembled.dci")
    for name, target in (("relative", "./mesh.su2"), ("hardlink", "other"), ("symlink", "other"),
                         ("config", "case.cfg"), ("history", "history_euler.csv"), ("result", "restart_euler.dat")):
        run(name, target, reject="output")
    run("restart", "input.dat", reject="output")
    run("dci", "input.dci", "OVERSET_DCI_FILENAME= ./input.dci", reject="output")
    run("mixsur", "wall.mixsur", "OVERSET_MIXSUR_FILENAME= ./wall.mixsur", reject="output")
    run("plt", "final/volume.plt", "OVERSET_TECPLOT= YES\nOVERSET_TECPLOT_DIR= ./final", reject="output")

    # Retain only background receivers immediately adjacent to holes.
    points, cells, markers = read_mesh(work / "mesh.su2")
    _, (adj, _, bg, _, _, _) = audit_mesh(points, cells, markers)
    holes, rows = read_assembly(work / "auto/assembled.dci", len(points))
    keep = {r for r in rows if r not in bg or adj[r] & holes}
    require(len(keep) < len(rows), "Missing outer receiver layer")
    with (work / "thin.dci").open("w") as f:
        print("SU2_DCI 1", file=f)
        print(len(points), len(holes), len(keep), file=f)
        print(*sorted(holes), file=f)
        for r in sorted(keep):
            print(r, len(rows[r]), *(v for pair in rows[r].items() for v in pair), file=f)
    thin = "OVERSET_DCI_FILENAME= ../thin.dci"
    run("roe_one", "NONE", thin)
    run("msw_one", "NONE", thin, "MSW", "need two receiver layers")
    run("msw_two", "NONE", "OVERSET_DCI_FILENAME= ../auto/assembled.dci", "MSW")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--np", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    args = parser.parse_args()
    require(args.np >= 1, "Use a positive process count")
    root = Path(tempfile.mkdtemp(prefix="overset-guards-", dir=args.out))
    print(root, flush=True)
    check(args, root)
