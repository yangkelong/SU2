#!/bin/bash
# SPDX-License-Identifier: LGPL-2.1-or-later
set -eu
export HERE="$(cd "$(dirname "$0")" && pwd)"
python3 -B - <<'PY'
from pathlib import Path
import shlex,subprocess,json,os
r=Path(os.getenv('SU2_WEDGE_ROOT', 'runs/p42')).resolve()
r.mkdir(parents=True, exist_ok=True)
b=Path('build-serial')
m=Path('master').resolve()
row=next(x for x in json.loads((b/'compile_commands.json').read_text()) if x['file'].endswith('/CNEMOEulerSolver.cpp'))
cmd=shlex.split(row['command'])
os.environ['CPATH']=str(m/'SU2_CFD/include/interfaces')
subprocess.run(cmd[:cmd.index("-MD")]+['-I'+str(m), str(Path(os.environ['HERE'])/'relax.cpp'),'-o',str(r/'relax'),'-Wl,--start-group','SU2_CFD/src/libSU2core.a','Common/src/libSU2Common.a','-Wl,--end-group'],cwd=b,check=True)
PY
cd "${SU2_WEDGE_ROOT:-runs/p42}"
for n in 1440 2880;do ./relax "$n" "rk$n.csv";done
head -2 rk2880.csv;tail -1 rk2880.csv
