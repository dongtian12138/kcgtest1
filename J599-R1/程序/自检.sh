#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P="${J599_PYTHON:-../kcgtest1_工程审查/full/.venv/bin/python}"
if [[ ! -x "$P" ]];then P=python3;fi
if "$P" -c 'import mujoco,numpy' 2>/dev/null && command -v g++ >/dev/null;then
    "$P" 模型/check_model.py --mujoco
else
    "$P" 模型/check_model.py
    echo '此环境只做了 NumPy 静态核对。动力检具另需 Linux、g++ 和 mujoco 3.3.7。'
fi
