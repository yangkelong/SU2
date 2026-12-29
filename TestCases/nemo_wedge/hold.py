#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Diagnostic only. Hold the 440-step baseline mask fixed after the midpoint."""
from pathlib import Path
import os,subprocess,sys
import numpy as np
root=Path(os.getenv("SU2_WEDGE_ROOT", "runs/p42")).resolve()
name=sys.argv[1]
p=root/"cause"/name
n=(p/"record/order.bin").stat().st_size//8
events=np.fromfile(p/"record/events.bin",np.uint8).reshape(440,n)
path=p/"held"
path.mkdir()
(path/"record").mkdir()
replay=path/"replay"
replay.mkdir()
# Same first half, then hold the last pattern at completed step 220.
events[220:]=events[219]
events.tofile(path/'record/events.bin')
for f in ("run.cfg","mesh.su2"):(replay/f).write_bytes((p/'replay'/f).read_bytes())
env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",REPLAY="1",SU2_NEMO_LINEAR_REPORT="1")
with (replay/'solver.log').open('w') as log:
    subprocess.run([str(root/"trace_cpu"),"run.cfg"],cwd=replay,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
obs=np.fromfile(replay/'events.bin',np.uint8).reshape(440,n)
assert np.array_equal(events&64,obs&64)
