"""Read-only check of a B4 model directory or its saved input.json.
Reports file identity only. No controller is executed and no ground score is changed.
"""
from pathlib import Path
import argparse,json,hashlib,sys
from collections import Counter
BASE=Path(__file__).resolve().parent
reference=BASE/'模型/运行版本.json'
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def sha(f):
    with f.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def stable(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def group(s):
    if s in ('finish/evaluate.py','finish/ledger.hpp','finish/check.hpp','inspection.py','summary.py','physics/evaluate.hpp'):
        return '判定与记录'
    if s.startswith(('control/','branch/','challenge/'))or s in ('finish/schedule.py','profiles.py'):return '策略与流程'
    if s in ('finish/continuous.cpp','finish/drive.py','finish/start.py','finish/station.hpp','physics/dispatch.cpp',
             'physics/insert.cpp','twin/sequence.py','twin/dynamics.py','main.py','run.py'):return '积分与流程共用'
    if s in ('data/grasp.xml','data/surfaces.npz','finish/crossing.hpp','finish/insert_load.hpp','finish/plant.hpp',
             'finish/points.hpp','finish/socket.bin','finish/surface.hpp','physics/axis_filter.hpp','physics/contact.hpp',
             'physics/coupling.hpp','physics/geometry_data.hpp','physics/mate_tables.hpp','physics/tail.hpp','physics/transit.cpp'):
        return '连接器与接触'
    if s.startswith(('data/','twin/','physics/')):return '设备与仿真'
    return '其它输入'
def compare(ref,actual):
    return [(group(s),s,'新增'if s not in ref else '缺少'if s not in actual else '变化')for s in sorted(set(actual)|set(ref))
            if s not in ref or s not in actual or ref[s]!=actual[s]]
def audit(target,tag):
    doc=read(reference);entry=doc['models'][tag];ref=entry['source']
    if (target/'input.json').is_file():target=target/'input.json'
    build=target.is_dir()
    if build:
        actual={name:sha(target/name)for name in ref if (target/name).is_file()}
        additions=[p.relative_to(target).as_posix()for p in target.rglob('*')if p.is_file()
            and p.relative_to(target).parts[0]in {'physics','finish','twin','control','branch','challenge','data'}
            and p.suffix in {'.py','.cpp','.c','.hpp','.xml','.h','.cc','.inc','.bin','.npz'}
            and p.relative_to(target).as_posix()not in ref]
        for name in additions:actual[name]=sha(target/name)
        meta=target/'model_provenance.json'
        result=dict(check='model',model=tag,provenance=meta.exists()and sha(meta)==entry['provenance'])
    else:
        saved=read(target);actual=saved['source']
        first=not any(saved[k]for k in ('branch','from_grasp','entry_only','pickup_only','reuse','parent'))
        comparison=stable(dict(scene=saved['scene'],settings=saved['settings'],sub=saved['sub']))
        labels=[k for k,u in doc['cases'].items()if comparison==u]
        result=dict(check='input',model=tag,from_tray=first,matching_cases=labels,recorded_sub=saved['sub'])
    changes=compare(ref,actual)
    result.update(compared=len(ref),known_matches=sum(actual.get(k)==d for k,d in ref.items()),
        different=changes,difference_counts=dict(Counter(x[0]for x in changes)),
        same_run_inputs=not changes and (result['provenance']if build else bool(result['from_tray']and result['matching_cases'])))
    return result
def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target',type=Path,help='model directory or a saved run directory/input.json')
    p.add_argument('--model',required=True,choices=['A','B','C','TE'])
    p.add_argument('--exact',action='store_true',help='return status 1 for any tracked difference, including controller changes')
    p.add_argument('--json',action='store_true')
    opt=p.parse_args()
    r=audit(opt.target,opt.model)
    if opt.json:print(json.dumps(r,indent=2,ensure_ascii=False))
    else:
        print(f"{opt.model}    核对 {r['compared']} 项，完全相同 {r['known_matches']} 项")
        if r['check']=='model':print('构建元数据'+('相同'if r['provenance']else'有变化或缺失'))
        else:print('从托盘开始'if r['from_tray']else'分段或续跑','  ',','.join(r['matching_cases'])or'输入不在原八组内')
        for block,name,kind in r['different']:print(f'{block}    {kind}    {name}')
        print('记录范围内一致'if r['same_run_inputs']else'存在版本或输入差异')
        print('此项只核版本。装配成绩、物性和力峰可信度需分别审查。')
    if opt.exact and not r['same_run_inputs']:raise SystemExit(1)
if __name__=='__main__':cli()
