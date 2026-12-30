"""Compare independent simulation prefixes, including the pose and camera
at re-registration. Never overwrite any simulation or replay record."""
import sys,json,numpy as np
from pathlib import Path
from 整段复核 import table,sha,digest
def compare(z,v):
    e=z/'新策略/终检版'
    a,b=[e/k/'TE/TE_L09'for k in ('复位','后缘')]
    channels={}
    stages=table(a/'trace.csv.forces')
    count=sum(int(i['steps'])for i in stages if 0<=int(i['index'])<220)
    for k,n in [('thread.f64',18),('trace.csv.poses',31),('2.f64',22),('trace.csv.guard',78),('trace.csv.sensing',14),('bearing.f64',9),('trace.csv.mesh',4)]:
        x,y=[np.memmap(f/k,'<u8','r').reshape(-1,n)for f in (a,b)]
        s=min(len(x),len(y));different=np.flatnonzero(np.any(x[:s]!=y[:s],axis=1));same=int(different[0])if len(different)else s
        assert same>=(count//32 if n in (14,78)else count)
        assert digest(a/k,0,same,n)==digest(b/k,0,same,n)
        channels[k]=dict(common=same,width=n,sha=digest(b/k,0,same,n))
    common=['camera/wrist_417.npz','camera/wrist_428.npz','trace.csv.reset','trace.csv.at_208']
    src={k:sha(a/k)for k in common}
    assert all(sha(b/k)==src[k]for k in common)
    docs=[v/'终检'/('TE_L09_'+k+'.json')for k in ['phase','rear']]
    data=[json.loads(f.read_text())for f in docs]
    assert [q['second']['flange_steps']for q in data]==[101,0]
    assert all(q['orientation']['reset']==table(a/'trace.csv.reset')[0] for q in data)
    for q in data:assert q['original'][0]['current']=='1'and q['regrasp'][-1]['release']=='0'
    assert all(not x['held_after_retreat']and not x['scored']for x in data)
    obj=dict(common=src,streams=channels,step_before_registration=count,inputs={p.name:sha(p)for p in docs},code=sha(Path(__file__)),
             available_angle=float(data[0]['orientation']['reset']['span_deg']),inward=float(data[0]['orientation']['reset']['inward_deg']))
    (v/'同起点/TE09外移核对.json').write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
    print('views and baseline identical, first pose divergence after',channels['trace.csv.poses']['common'])
if __name__=='__main__':
    assert __debug__;compare(Path(sys.argv[1]),Path(sys.argv[2]))
