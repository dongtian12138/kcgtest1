#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd -P)
unset KCG_ASSETS PYTHONHOME PYTHONPATH
export PYTHONPATH="$root/finish:$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for py in "$root/../.venv/bin/python" "$root/.venv/bin/python" "$root/../../kcgtest1_工程审查/full/.venv/bin/python" python3; do
    if "$py" -B -c 'import sys, mujoco;sys.exit(mujoco.__version__!="3.3.7" or sys.version_info<(3,11))' 2>/dev/null; then
        exec "$py" -Bu "$root/main.py" "$@"
    fi
done
echo '当前环境缺少 MuJoCo 3.3.7 或 Python 3.11 以上，请按 README 安装。' >&2
exit 1
