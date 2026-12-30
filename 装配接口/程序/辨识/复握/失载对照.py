"""Check whether a zero in the measured finger-to-ring pressure channels
also corresponds to a loss of geometric contact in the recorded pre-pose.
No extrapolation to sub-step flight durations and no trajectory editing.
"""
from pathlib import Path
import sys,json,time
import numpy as np,mujoco as mj
from 承载位置 import load,sha,read,table
def evaluate(trial,store):
    p=trial/'finish';mtr=trial.with_name(trial.name+'-meter')
    rec=read(store/'整程'/(trial.name+'.json'));assert rec['native_ok']
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'));d=mj.MjData(m)
    load(m,d,trial);m.opt.timestep=1./7680.
    y=np.memmap(mtr/'2.f64','<f8','r').reshape(-1,22)
    q=np.memmap(p/'trajectory.csv.poses','<f8','r').reshape(-1,31)
    x=np.memmap(p/'m2_steps.f64','<f8','r').reshape(-1,18)
    assert len(q)==len(x)==len(y)==rec['receipt']['late']
    files=[p/'m2_steps.f64',p/'trajectory.csv.poses',trial/'start/live.mjb',p/'trajectory.csv.forces',mtr/'2.f64']
    manifest=read(trial/'manifest.json')
    assert all(sha(k)==manifest[str(k.relative_to(trial))]for k in files[:-1])
    assert sha(files[-1])==read(mtr/'summary.json')['stages']['finish']['file_sha256']
    hand={int(b):i+1 for i,j in enumerate((18,13,9))for b in m.jnt_bodyid[j:j+3]}
    def reproduce(i):
        assert i>0
        d.qpos[:]=q[i-1,1:];mj.mj_fwdPosition(m,d);contacts=[]
        for c in d.contact:
            u,v=m.geom_bodyid[c.geom]
            if v==26 and u in hand:group=hand[u]
            elif u==26 and v in hand:group=hand[v]
            else:continue
            contacts.append(dict(finger=group,gap_um=1000.*float(c.dist),pair=[m.geom(g).name for g in c.geom]))
        return dict(step=int(i),time_s=y[i,0],contacts=contacts,finger_N=y[i,[17,11,5]].tolist(),thread_N=x[i,9],depth_mm=x[i,16])
    s=0;events=[];hist=np.zeros(4,dtype=np.int64);total=0;stages=[]
    for row in table(p/'trajectory.csv.forces'):
        num=int(row['index']);n=int(row['steps'])
        if num<0:continue
        if int(row['act'])==6:
            z=y[s:s+n];k=(z[:,[17,11,5]]>0.).sum(1);cnt=np.bincount(k,minlength=4);hist+=cnt;total+=n
            assert int(row['no_ring'])==cnt[0] and int(row['under_three'])==cnt[:3].sum()
            assert cnt.tolist()==next(t['with_0_to_3_fingers']for t in rec['ring_ledger'] if t['index']==num)
            stages.append(dict(index=num,steps=n,positive_ring_0_to_3=cnt.tolist(),time_without_ring_s=cnt[0]/7680.))
            zero=np.flatnonzero(k==0)
            for run in np.split(zero,np.flatnonzero(np.diff(zero)>1)+1):
                if len(run)==0:continue
                i=int(run[0])+s;j=int(run[-1])+s
                # Bound the output size if a future trajectory is very long.
                indices=sorted(set([i-1,i,(i+j)//2,j,j+1]))
                sample=[reproduce(u)for u in indices if 0<u<len(q)]
                events.append(dict(index=num,first=i,last=j,count=len(run),duration_s=len(run)/7680.,
                    min_thread_N=x[i:j+1,9].min(),min_depth_mm=x[i:j+1,16].min(),sample=sample,
                    has_geometric_contact=any(v['contacts']for v in sample if i<=v['step']<=j)))
        s+=n
    assert s==len(y)and sum(e['count']for e in events)==hist[0]
    r=dict(tag=trial.name,observational=True,trajectory=sha(trial/'manifest.json'),digest={k.name:sha(k)for k in files},
       rotation_steps=total,positive_ring_0_to_3=hist.tolist(),events=events,rotations=stages,source=sha(Path(__file__)))
    out=store/'瞬时失载';out.mkdir(parents=True,exist_ok=True)
    (out/(trial.name+'.json')).write_text(json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+'\n')
    print(trial.name,total,hist,[(e['index'],e['count'],round(e['min_thread_N'],2),e['has_geometric_contact'])for e in events[:10]])
if __name__=='__main__':
    assert __debug__;evaluate(*[Path(i).resolve()for i in sys.argv[1:3]])
