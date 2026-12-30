"""Record statuses (including aborted trials) and mesh counters before compression."""
from 工作牙统计 import inspect
from pathlib import Path
from 峰值 import digest,read
import json,re,argparse,os
def audit(folder,out):
    name=folder.name;m=folder.with_name(name+'-meter');f=read(folder/'result.json')
    info=read(m/'summary.json');summary=info['stages']
    log=folder.with_suffix('.log').read_text(errors='replace')
    assert f['outcome']==info['outcome'] and digest(folder/'result.json')==info['evidence_sha']
    assert f['outcome'] in log
    b=dict(trial=name,outcome=f['outcome'],reason=f.get('reason'),receipt=info['evidence_sha'],
        starts_from_tray=True,phases={},thread=None,exception=None)
    orig=read(folder/'input.json')
    assert not any(orig[q] for q in ('from_grasp','branch','entry_only','pickup_only','parent','reuse'))
    b['model_files']={n:s for n,s in orig['source'].items() if n in ('finish/surface.hpp','finish/crossing.hpp','physics/mate_tables.hpp','physics/coupling.hpp','finish/plant.hpp','finish/socket.bin','data/grasp.xml')}
    b['scene']=orig['scene'];b['input_sha']=digest(folder/'input.json')
    for i,k in enumerate(('transfer','entry','finish')):
        if k in summary:
            r=summary[k];assert r['file_sha256']==digest(m/f'{i}.f64')
            b['phases'][k]={x:r[x]for x in ('file_sha256','steps','Hz')}
    if 'finish'in summary:
        a=summary['finish']
        b['carry_sha']=digest(folder/'start/carry.npz')
        b['thread']=inspect(name,m/'m2_steps.f64',a['steps'],a['Hz'])
        if 'unresolved thread penetration'in log:
            line=[l for l in log.splitlines()if 'M2 pre-step t=' in l][-1]
            b['exception']={k:float(v) for k,v in re.findall(r'(\w+)=([-+.\deE]+)',line)}
            assert b['exception']['min_d_mm']< -b['exception']['bound_mm']
    out.mkdir(parents=True,exist_ok=True)
    (out/(name+'.json')).write_text(json.dumps(b,ensure_ascii=False,indent=2)+'\n')
    if name.startswith(('B_','A_'))and 'hold' not in f:
        dest=out.parent/'地面'/name;dest.mkdir(exist_ok=True,parents=True)
        (dest/'证据.json').write_text(json.dumps(dict(summary=dict(status=f['outcome'],reason=f.get('reason')),
          receipt={'input.json':b['input_sha'],'result.json':info['evidence_sha']},load_record=info,failure=b['exception']),ensure_ascii=False,indent=2)+'\n')
    print(name,b['outcome'],None if not b['thread']else [round(b['thread']['Nmax'],2),b['thread']['fill_steps']],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trials',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True)
    u=p.parse_args()
    for x in u.trials:audit(x,u.out)
