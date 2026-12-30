"""After optical estimation, decode the true relative rotation at the
identical exposure times. Compare ring-in-socket with ring-in-hand. Rotation
increments are projected on each initial local z axis, positive tightening.
"""
import sys,csv,json,math
from pathlib import Path
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
from 整程 import sha,read
def swing(a,b):
    d=a.T@b
    return math.degrees(math.atan2(d[1,0]-d[0,1],d[0,0]+d[1,1]))
def inspect(m,r,saved,obs):
    d=mj.MjData(m)
    with np.load(r/'start/carry.npz')as s:mj.mj_setState(m,d,s['live'],mj.mjtState.mjSTATE_INTEGRATION)
    pos=np.memmap(saved/'trace.csv.poses','<f8','r').reshape(-1,31)
    result=read(obs);assert result['code']==sha(here/'腕机估角.py')
    assert result['blank']==sha(r/'pickup/depth.npz')
    assert result['case']==r.name and result['active']==False
    M=[];drift=[]
    def frame(b):return d.body(b).xmat.reshape(3,3).copy()
    for v in result['input_records']:
        i=np.searchsorted(pos[:,0],v['time_s']-1.e-8)
        assert abs(pos[i,0]-v['time_s'])<1.e-7
        d.qpos[:]=pos[i,1:];mj.mj_kinematics(m,d)
        hand=frame('frozen_hand');nut=frame('ring');seat=frame('socket')
        M.append([seat.T@nut,seat.T@hand,hand.T@nut])
    increments=np.array([[swing(u,v)for u,v in zip(a,b)] for a,b in zip(M,M[1:])])
    # A physical change of >= 22.5 degrees between exposures is
    # ambiguous to a sensor looking at eight externally identical slots.
    ring,wrist,slip=map(float,increments.sum(axis=0))
    rec=dict(name=r.name,branch=result['branch'],frames=len(M),source=sha(obs),poses=sha(saved/'trace.csv.poses'),
             true_ring_deg=ring,true_wrist_deg=wrist,true_hand_relative_deg=slip,alias=bool(abs(increments[:,0]).max()>=22.5),
             estimated=result.get('sleeve_deg'),error_deg=None,relative_error=None,software=sha(Path(__file__)))
    if rec['estimated']is not None:
        rec['error_deg']=result['sleeve_deg']-ring
        rec['relative_error']=result['relative_deg']-slip
    print(r.name,result['branch'],len(M),round(ring,3),round(wrist,3),round(slip,3),rec['estimated'],
        round(rec['error_deg'],3)if rec['error_deg']is not None else '-',rec['alias'])
    return rec
def run(z,dest):
    work=z/'新策略';ref=dest/'腕机角度';tests=[]
    for label,d in {
      'C_L01':dict(first='C_L01/repeat',repeat='C_L01/repeat',offset='C_L01/offset',shoulder='握位/C_L01/shoulder5',deeper='握位/C_L01/rib5'),
      'TE_L09':dict(first='测高/TE_L09/repeat',repeat='测高/TE_L09/repeat',shoulder='握位/TE_L09/shoulder5'),
      'A_L05':dict(first='握位/A_L05/rib5',shoulder='握位/A_L05/shoulder5'),
      'B_L05':dict(shoulder='未许可复验/B_L05/shoulder5')}.items():
        trial=z/'记录'/label;f=trial/'start/live.mjb'
        assert sha(f)==read(trial/'manifest.json')['start/live.mjb']
        m=mj.MjModel.from_binary_path(str(f))
        for k,n in d.items():
            file=ref/(label+'_'+k+'.json')
            visibility=read(work/'测角'/label/k/'visibility.json')
            assert visibility['physical']==sha(work/n/'trace.csv.poses')
            history=read(file)
            assert len(history['input_records'])==len(visibility['shots'])
            for a,b in zip(history['input_records'],visibility['shots']):
                assert a['time_s']==b['time']and b['camera']=='wrist'
                assert a['sha']==sha(work/'测角'/label/k/a['sample'])
            tests.append(inspect(m,trial,work/n,file))
    (dest/'实测时刻对照.json').write_text(json.dumps(tests,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;run(*[Path(t).resolve()for t in sys.argv[1:3]])
