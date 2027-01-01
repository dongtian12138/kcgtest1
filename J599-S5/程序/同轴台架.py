"""在独立输出目录复跑同轴台架。只需要 Python、NumPy、SciPy、g++。"""
from pathlib import Path
import argparse
from 同轴工具 import DEFAULT
from 单头与空程 import free_set,mid_set
from 同轴扫描 import sweep_set,differential
from 换向与游隙 import full_set
from 载荷补验 import detached,impulse_check
from 末段加载 import final_degrees
from 同轴补验 import evaluate
from 复核同轴 import verify


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,required=True,help='自选复算输出目录')
    arg = ap.parse_args()
    if not __debug__:
        raise RuntimeError('请勿以 -O 或 -OO 关闭数值核验')
    root = arg.dest
    root.mkdir(exist_ok=True,parents=True)
    free_set(root)
    mid_set(root)
    sweep_set(root)
    differential(root)
    full_set(root)
    final_degrees(root)
    evaluate(root)
    detached(root)
    impulse_check(root)
    summary = verify(root,write=True)
    print('完整步长矩阵',summary['completed_time_step_cycles'],'/',summary['step_cycles'])
    print('附件对照差异',len(summary['proposal_differences']),'项，详见',root/'T2至T7.csv')


if __name__=='__main__':
    main()
