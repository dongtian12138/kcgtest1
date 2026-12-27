"""Create the two reversible 3.5 Nm comparisons in a new workspace.
No change to the source copy, to a running robot, or to an existing result.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import shutil
import json

HERE=Path(__file__).resolve().parent
INPUT=json.loads((HERE/'input.json').read_text(encoding='utf-8'))
TRACKS=('start/entry.csv','start/packets.npz','start/carry.npz','start/poses.npy',
        'finish/trajectory.csv','finish/trajectory.csv.poses','finish/trajectory.csv.ticks',
        'finish/trajectory.csv.forces','finish/phases.csv','finish/carry.npz','path.npz')

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check(case):
    desired=json.loads((HERE/'十一项复跑.json').read_text(encoding='utf-8'))
    if set(desired)!=set(TRACKS):
        raise ValueError("摘要指向的项目集合不完整")
    missing=[]
    for name in TRACKS:
        good=(case/name).is_file() and desired[name]==digest(case/name)
        print("一致" if good else "缺失或不同",name)
        if not good:
            missing.append(name)
    if missing:
        raise SystemExit("未逐字节重现。请核对版本、编译器、数值库和独立的物理结论。")

def create(src,out):
    if src==out or out.is_relative_to(src) or out.exists():
        raise ValueError("请用原程序目录外一个不存在的输出目录")
    old='forcerange="-4000000 4000000"'
    new='forcerange="-3500000 3500000"'
    xml=src/'data/grasp.xml'
    if digest(xml)!='74ab5f59c352434c883bcf6dd144fb9f24e71a5a54f9e2ab860c8f5b6bef505f':
        raise ValueError("请选择独立演示版的原始机构模型")
    text=xml.read_text(encoding='utf-8')
    if text.count(old)!=3:
        raise ValueError("缺少三路位置驱动")
    other=src/'settings.toml'
    s=other.read_text(encoding='utf-8')
    if s.count('late = 12.0')!=1:
        raise ValueError("演示版的轴向辅助配置不同")
    for name,key in INPUT['source'].items():
        if name!='data/grasp.xml' and digest(src/name)!=key:
            raise ValueError("不同的代码或资产 "+name)
    out.mkdir(parents=True)
    for name in [*INPUT['source'],'settings.toml','requirements.txt','run.sh']:
        source=src/name
        target=out/name
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(source,target)
    (out/'data/grasp.xml').write_text(text.replace(old,new),encoding='utf-8')
    (out/'less.toml').write_text(s.replace("late = 12.0","late = 3.0"),encoding='utf-8')
    if digest(out/'data/grasp.xml')!=INPUT['source']['data/grasp.xml'] or digest(out/'less.toml')!='b90cf538650a7a97db0e0c0dcf68769d4d433e7f1d838ce626dedd78cc43d603':
        raise ValueError("派生版本没有复原试验设置")
    print("已在新目录生成 3.5 N·m 仿真模型",out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=HERE.parents[1]/'盲扫装配')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--check',type=Path)
    a=ap.parse_args()
    if a.check and not a.out:
        check(a.check)
    elif a.out and not a.check:
        create(a.source.resolve(),a.out.resolve())
    else:
        ap.error("需要指定 --out 或 --check 其中之一")
