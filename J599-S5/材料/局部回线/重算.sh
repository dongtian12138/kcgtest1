#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${J599_PY:-python3}"
if ! "$py" -B -c 'import numpy,scipy' 2>/dev/null; then py="${J599_CQ:-connector-cadquery}"; fi
case "${1:-check}" in
solve)
    "$py" -Bu 程序/独立网格.py
    "$py" -Bu 程序/生成接触.py --publish
    ;;
tables) "$py" -Bu 程序/生成接触.py --publish ;;
check) ;;
*) echo 'check | tables | solve' >&2; exit 2 ;;
esac
"$py" -Bu 程序/完整清单.py
"$py" -Bu 程序/圆角复审.py
"$py" -Bu 程序/检验接触.py
"$py" -Bu 程序/回线能量.py
"$py" -Bu 程序/增量审核.py
"$py" -Bu 程序/倾角检查.py
"$py" -Bu 程序/结果摘要.py
"$py" -Bu 程序/界面输入.py
