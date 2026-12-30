"""Report what actually happened before a rotation stop. No terminal hold is inferred."""
from pathlib import Path
import json,argparse
import numpy as np
from 峰值 import read,digest
root=Path(__file__).resolve().parents[1]
def partial(d):
    end=read(d/'result.json');assert end['outcome']=='STOP_ROTATION'and 'hold'not in end
    q=d/'finish'
    a=read(q/'request.json')
    m=read(d.with_name(d.name+'-meter')/'summary.json')
    assert digest(d/'result.json')==m['evidence_sha']
    v=np.genfromtxt(q/'trajectory.csv.forces',delimiter=',',names=True,ndmin=1)
    with (q/'trajectory.csv').open()as stream:columns=stream.readline().strip().split(',')
    angles=np.loadtxt(q/'trajectory.csv',delimiter=',',skiprows=1,usecols=[columns.index(k) for k in ('t','item_z','spin')])
    p=np.genfromtxt(q/'phases.csv',delimiter=',',names=True,ndmin=1)
    motion=v[v['act']==6.]
    assert len(motion)>0 and -1 not in v['index']
    assert int(sum(v['steps']))==m['stages']['finish']['steps']
    assert abs(float(v[-1]['depth1'])+angles[-1,1])<1.e-6
    assert np.allclose(np.diff(v['t0']),v['steps'][:-1]/(a['sub']*1920),atol=1.e-6)
    assert not any(m['extrapolated'].values())
    r=dict(key=d.name,stop=end['outcome'],reason=end['reason'],last_depth_mm=float(v[-1]['depth1']),
        maximum_depth_mm=float(max(v['max_depth'])),max_shoulder_N=float(max(v['max_stop'])),
        handoff_depth_mm=float(p['depth'][1]),executed_turn_actions=len(motion),elapsed_s=float(angles[-1,0]),
        observed_net_deg=float(np.degrees(angles[-1,2]-angles[0,2])),requested_turn_actions=sum(x[0]==6 for x in a['actions']),
        last_turn_step=int(motion[-1]['index']),final_hold_record=False,
        hashes={p:digest(q/p) for p in ('phases.csv','trajectory.csv','trajectory.csv.forces','request.json')})
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,default=root/'验证/静摩擦/中止');u=p.parse_args()
    data=partial(u.run.resolve());u.out.mkdir(exist_ok=True,parents=True)
    (u.out/(u.run.name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in data.items()if k!='hashes'})
