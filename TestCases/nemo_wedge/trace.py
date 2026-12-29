#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Standalone serial counterfactual instrument. No changes to SU2 or the original executables."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

root=Path(os.getenv("SU2_WEDGE_ROOT", "runs/p42")).resolve()
base=root.parents[1]
src=(base/"src/SU2_CFD/src/solvers").resolve()
build=base/"build-native"
binary=root/"trace_cpu"
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  CPATH=str(base/"src/SU2_CFD/include/interfaces"), SU2_NEMO_LINEAR_REPORT="1")

def compile_trace():
    source=(src/"CNEMOEulerSolver.cpp").read_text()
    def insert(needle, injection):
        nonlocal source
        assert source.count(needle)==1, needle
        source=source.replace(needle,injection+"\n"+needle)
    insert('  for(auto iEdge = 0ul; iEdge < geometry->GetnEdge(); iEdge++) {',r"""
  // Single process/thread and one zone. One record per edge side.
  const auto count = 2 * geometry->GetnEdge();
  static FILE* out = std::fopen("events.bin","wb");
  static FILE* mapping = std::fopen("order.bin","wb");
  static FILE* replay = std::getenv("REPLAY") ? std::fopen("../record/events.bin","rb") : nullptr;
  if (!out || !mapping || (std::getenv("REPLAY") && !replay)) std::abort();
  std::vector<unsigned char> flags(count), replayed(count);
  if (replay && std::fread(replayed.data(), 1, count, replay)!=count) std::abort();
  if (config->GetInnerIter()==0) {
    for(unsigned long e=0; e<geometry->GetnEdge(); ++e) {
      for (unsigned side=0; side<2; ++side){
        unsigned long id = geometry->nodes->GetGlobalIndex(geometry->edges->GetNode(e, side));
        if (std::fwrite(&id,sizeof(id),1,mapping)!=1) std::abort();
      }
    }
  }
""")
    insert('      bool bad_i = false, bad_j = false;', r"""
      for (unsigned k=0; k<5; ++k) {
        if (Primitive_i[k] < 0.) flags[2*iEdge] |= (1<<k);
        if (Primitive_j[k] < 0.) flags[2*iEdge+1] |= (1<<k);
      }
""")
    insert('      nodes->SetNon_Physical(iPoint, chk_err_i);', r"""
      if (chk_err_i) flags[2*iEdge] |= 32;
      if (chk_err_j) flags[2*iEdge+1] |= 32;
""")
    insert('      counter_local += chk_err_i + chk_err_j;', r"""
      if (replay) {
        chk_err_i |= (replayed[2*iEdge] & 64) != 0;
        chk_err_j |= (replayed[2*iEdge+1] & 64) != 0;
      }
      if (chk_err_i) flags[2*iEdge] |= 64;
      if (chk_err_j) flags[2*iEdge+1] |= 64;
""")
    insert('  if (positive && std::getenv("SU2_NEMO_LINEAR_REPORT") && rank == MASTER_NODE) {',r"""
  if (std::fwrite(flags.data(),1,count,out)!=count) std::abort();
""")
    (root/"instrumented.cpp").write_text(source)
    row=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('solvers/CNEMOEulerSolver.cpp'))
    cmd=shlex.split(row["command"])
    obj=str(root/"instrumented.o")
    subprocess.run(cmd[:cmd.index("-MD")]+["-I"+str(src),"-c",str(root/"instrumented.cpp"),"-o",obj],cwd=build,check=True)
    link=["c++","-o",str(binary),"SU2_CFD/src/SU2_CFD.p/SU2_CFD.cpp.o",obj,"-Wl,--start-group",
          "SU2_CFD/src/libSU2core.a","Common/src/libSU2Common.a","-Wl,--end-group"]
    subprocess.run(link,cwd=build,check=True)

def run(name):
    folder=root/"cause"/name
    for stage in ("record","replay"):
        path=folder/stage
        path.mkdir(parents=True)
        ref=root/"scaled"/name/("cpu" if stage=="replay" else "stock")
        for file in ["mesh.su2","run.cfg"]:
            (path/file).write_bytes((ref/file).read_bytes())
        env=os.environ.copy()
        env.pop("REPLAY",None)
        if stage=="replay":env["REPLAY"]="1"
        with (path/"solver.log").open("w") as f:
            subprocess.run([str(binary),"run.cfg"],cwd=path,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        print(name,stage,"complete",flush=True)
if __name__=="__main__":
    if sys.argv[1]=="build":compile_trace()
    else:run(sys.argv[1])
