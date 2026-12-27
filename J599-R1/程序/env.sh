#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
P="${J599_PYTHON:-$ROOT/../kcgtest1_工程审查/full/.venv/bin/python}"
if [[ ! -x "$P" ]]; then P=$(command -v python3); fi
C="${J599_CAD_PYTHON:-$HOME/.local/bin/connector-cadquery}"
R=/tmp/kcg-review.mNP5f2a8/repo
J="$ROOT/../J35螺纹修复与盲测/方法"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
T="${J599_TOOLS_PYTHON:-/tmp/kcg-review.mNP5f2a8/env/bin/python}"
if [[ ! -x "$T" ]];then T=$P;fi
export PYTHONPATH="$ROOT/模型:$ROOT/程序${PYTHONPATH:+:$PYTHONPATH}"
export GMSH_NUM_THREADS=1 OMP_THREAD_LIMIT=1 TBB_NUM_THREADS=1
