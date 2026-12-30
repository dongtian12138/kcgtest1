"""Verify the launch snapshots and challenge the version checker on changed
control, plant, instrumentation and restart metadata. Never run a modified model.
"""
import hashlib,json,sys,tempfile,argparse
from pathlib import Path
import copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 版本核对 import audit,BASE,reference,sha,read
def run(models,runs,out):
    approved=read(reference);items=[]
    for k in ('A','B','C','TE'):
        model=audit(models/k,k)
        assert model['same_run_inputs']and model['known_matches']==99
        for name in (['2042_local'] if k in ('A','B')else approved['cases']):
            child=k+'_'+name
            p=runs/child/'input.json';record=audit(p,k)
            assert record['same_run_inputs']and record['matching_cases']==[name]and record['known_matches']==99
            items.append(dict(trial=child,source_files=record['known_matches'],from_tray=record['from_tray'],input_sha=sha(p),
                           model=approved['models'][k]['provenance']))
    altered=[]
    with tempfile.TemporaryDirectory()as folder:
        f=Path(folder)/'input.json';x=read(runs/'C_2034_edge/input.json')
        for key,group in [('control/seek.hpp','策略与流程'),('finish/evaluate.py','判定与记录'),
                          ('finish/socket.bin','连接器与接触'),('finish/continuous.cpp','积分与流程共用'),('twin/camera.py','设备与仿真')]:
            v=copy.deepcopy(x);v['source'][key]='0'*64
            f.write_text(json.dumps(v));c=audit(f,'C')
            assert c['different']==[(group,key,'变化')]and not c['same_run_inputs']
            altered.append(dict(synthetic_field=key,expected=group,detected=c['different'][0][0]))
        for key,value in [('sub',8),('entry_only',True)]:
            v=copy.deepcopy(x);v[key]=value
            f.write_text(json.dumps(v));c=audit(f,'C')
            assert not c['different'] and not c['same_run_inputs']
            altered.append(dict(synthetic_field=key,expected=False,detected=c['same_run_inputs']))
        assert not audit(runs/'C_2042_local','TE')['same_run_inputs']
    assert len(items)==18
    doc=dict(file=sha(reference),from_tray=items,detect=altered,wrong_model_detected=True,source_checker=sha(BASE/'版本核对.py'))
    out.mkdir(exist_ok=True,parents=True)
    (out/'启动输入.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n')
    print('version check',len(items),'matching cases',len(altered)+1,'changed inputs detected')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('models',type=Path);p.add_argument('runs',type=Path)
    p.add_argument('--out',type=Path,default=BASE/'验证/导向/核验');a=p.parse_args();run(a.models,a.runs,a.out)
