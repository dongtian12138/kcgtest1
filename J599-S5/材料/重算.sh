#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CCX_NPROC_STIFFNESS=1 CCX_NPROC_RESULTS=1 NUMBER_OF_CPUS=1
export PYTHONDONTWRITEBYTECODE=1
python_bin="${J599_PY:-python3}"
cad_bin="${J599_CQ:-connector-cadquery}"
if ! "$python_bin" -B -c 'import numpy,scipy' 2>/dev/null; then python_bin="$cad_bin"; fi
case "${1:-check}" in
check)
    "$python_bin" -Bu 程序/材料复核.py
    ;;
cad)
    "$cad_bin" -Bu 程序/重建簧片.py
    ;;
tables)
    "$python_bin" -Bu 程序/夹簧力表.py
    "$python_bin" -Bu 程序/屏蔽簧力表.py
    "$python_bin" -Bu 程序/移动导出.py
    "$python_bin" -Bu 程序/力表交付.py
    "$python_bin" -Bu 程序/材料复核.py
    ;;
metals)
    "$cad_bin" -Bu 程序/重建簧片.py
    "$cad_bin" -Bu 程序/二次单元.py 120_4 140_4 150_4 140_3 150_3
    "$cad_bin" -Bu 程序/夹簧力表.py
    "$cad_bin" -Bu 程序/夹簧非线性.py
    spec=(9450_107_3 9450_107_2 10505_107_3 9800_107_3 9450_100_3 9450_115_3)
    "$cad_bin" -Bu 程序/屏蔽簧径向.py "${spec[@]}"
    "$cad_bin" -Bu 程序/前缘复算.py shield_09450_107_L2 shield_09450_107_L3
    "$cad_bin" -Bu 程序/屏蔽簧柔度.py "${spec[@]}"
    "$cad_bin" -Bu 程序/屏蔽簧变形对照.py
    "$cad_bin" -Bu 程序/屏蔽簧力表.py
    "$cad_bin" -Bu 程序/移动导出.py
    "$cad_bin" -Bu 程序/力表交付.py
    "$cad_bin" -Bu 程序/材料复核.py
    ;;
seal)
    "$python_bin" -Bu 程序/胶唇反力分解.py
    "$python_bin" -Bu 程序/反肩扰动.py 12000 free 6000 24000 R005
    LIP_ACCELERATE=1 LIP_LOCAL_ITERATIONS=500 "$python_bin" -Bu 程序/反肩扰动.py R010
    "$python_bin" -Bu 程序/卸载边界.py 3 120 nominal free straight wire penalty
    "$python_bin" -Bu 程序/局部回转.py
    "$python_bin" -Bu 程序/材料复核.py
    ;;
coarse)
    "$python_bin" -Bu 程序/复算局部回线.py empty 8 4 14.90 14.84 14.98 14.80 14.88 14.96 14.59 14.66 14.76 14.82 14.86 14.94 14.83 14.85 15.0114
    "$python_bin" -Bu 程序/复算局部回线.py socket 8 4 14.90 14.84 14.98 14.80 14.88 14.96 14.59 14.66 14.76 14.82 14.86 14.94 14.83 14.85 15.0114
    "$python_bin" -Bu 程序/复算局部回线.py empty 10 5 14.90 14.98
    "$python_bin" -Bu 程序/复算局部回线.py socket 10 5 14.90 14.98
    "$python_bin" -Bu 程序/复算局部回线.py empty 8 2 14.90 14.98
    "$python_bin" -Bu 程序/回线建表.py --publish
    "$python_bin" -Bu 程序/回线验证.py
    ;;
*) printf '%s\n' 'check | cad | tables | metals | seal | coarse' >&2; exit 2 ;;
esac
