#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
unset KCG_ASSETS PYTHONHOME PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for py in "$root/.venv/bin/python" "$root/../../kcgtest1_工程审查/full/.venv/bin/python" python3; do
    if "$py" -B -c 'import sys,mujoco;sys.exit(mujoco.__version__!="3.3.7" or sys.version_info<(3,11))' 2>/dev/null; then
        exec "$py" -Bu "$root/replay/export.py" "$@"
    fi
done
echo '请先按 README 安装仿真使用的 Python 环境。' >&2
exit 1
