#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
root=$(realpath ../..)
: "${P:=$root/盲扫装配/.venv/bin/python}"
if [[ ! -x "$P" ]];then P="$root/../kcgtest1_工程审查/full/.venv/bin/python"; fi
if [[ ! -x "$P" ]];then P=python3; fi
sdk=$("$P" -c 'import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)')
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
export AUDIT_LIB="$tmp"
trap 'rm -rf -- "$tmp"' EXIT
g++ -std=c++17 -O3 -ffp-contract=off -march=native -fPIC -shared -Wall -Wextra -I"$sdk/include" -I"$root/盲扫装配/finish" sheets.cpp "$sdk"/libmujoco.so.* -Wl,-rpath,"$sdk" -o "$tmp/sheets-core.so"
mkdir -p "$root/runs"
dir=$(mktemp -d "$root/runs/牙面重算.XXXXXX")
echo "$dir"
"$P" -Bu sheet.py "$root/大错角全程" core 1 0 88 "$dir/1693_demo"
"$P" -Bu sheet.py "$root/独立全程" core 1 0 88 "$dir/1688_demo"
"$P" -B - "$dir" <<'PY'
from pathlib import Path
import json,numpy as np,sys
for k in ('1693_demo','1688_demo'):
 p=Path(sys.argv[1])
 a,b=[json.loads((base/(k+'.json')).read_text()) for base in [Path('.'),p]]
 a.pop('elapsed');b.pop('elapsed')
 for f in ['poses','possible','proper','proper_positive','proper_missing','logged','logged_positive','logged_missing','FCL_difference']:
    if a[f]!=b[f]:raise ValueError((k,f,a[f],b[f]))
 with np.load(k+'.npz')as u,np.load(p/(k+'.npz'))as v:
    if not np.array_equal(u['steps'],v['steps']):raise ValueError(k+' 交叉集合有变化')
 print(k,'交叉姿态和计数一致')
PY
