"""Certify whether any of the 128 lip latches could have switched before
a restart. The bound maximizes over the entire disk containing the 128
stations. It does not assume that zero metal force means zero lip memory."""
import sys,re,hashlib,json,csv,lzma
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
from 槽边传力 import table,read,sha
def audit(d,v):
    e=d/'定心整程';tag='A_L09';r=e/'整程'/tag;root=e/'原始流存档'/tag
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));x=mj.MjData(m)
    with np.load(r/'start/carry.npz') as f:mj.mj_setState(m,x,f['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,x)
    frame=x.body('socket');axis=frame.xmat.reshape(3,3)[:,2].copy();pos=frame.xpos.copy()
    assert x.body('instrumented_tool').id==25 and m.body_parentid[25]==0
    geometry=e/'A/模型/physics/mate_tables.hpp';spec=geometry.read_text()
    def num(k):return float(re.search('double '+k+r'\s*=\s*([0-9.eE+-]+)',spec).group(1))
    lip=num('lip_a');stop=num('shoulder')
    anchors=next(s for s in spec.splitlines()if 'axes[128][2]'in s)
    pairs=np.asarray([[float(a),float(b)]for a,b in re.findall(r'\{([-+.0-9eE]+),([-+.0-9eE]+)\}',anchors)])
    assert pairs.shape==(128,2)
    radius=float(np.max(np.hypot(*pairs.T)))
    def test(q):
        a=q[:,22:25];A=Rotation.from_quat(q[:,[26,27,28,25]]).as_matrix()
        z=A.transpose(0,2,1)@axis
        D=-(a-pos)@axis;B=D+radius*np.linalg.norm(z[:,:2],axis=1)+lip*(1-z[:,2])
        assert np.isfinite(B).all()and np.min(z[:,2])>.90
        return float(max(B)),float(max(D))
    plan=read(v/'余隙/前序一致.json');base=plan['first']
    h=read(root/'inventory.json')[tag+'/finish/trajectory.csv.poses'];p=root/tag/'finish/trajectory.csv.poses.xz'
    assert sha(p)==h['archive']
    first=dict(samples=0,top=-1e9,depth=-1e9)
    with lzma.open(p,'rb')as f:
        while first['samples']<base:
            n=min(base-first['samples'],30000)
            q=np.frombuffer(f.read(n*31*8),'<f8').reshape(n,31)
            upper,depth=test(q)
            first.update(samples=first['samples']+n,top=max(first['top'],upper),depth=max(first['depth'],depth))
    # Initial pre-step state of the finish trial.
    initial=np.concatenate([[x.time],x.qpos])[None,:]
    upper,depth=test(initial)
    first.update(top=max(first['top'],upper),depth=max(first['depth'],depth))
    b=d/'重新取证/A'/tag;rows=table(b/'trace.csv.forces')
    n=sum(int(w['steps'])for w in rows if 0<=int(w['index'])<253)
    q=np.memmap(b/'trace.csv.poses','<f8',mode='r').reshape(-1,31)[:n]
    assert abs(q[0,0]-float(rows[0]['t0'])-1./7680)<1.e-7
    upper,depth=test(q);second=dict(samples=n,top=upper,depth=depth)
    assert max(first['top'],second['top'])<stop
    out=dict(tag=tag,source=sha(geometry),latch=sha(e/'A/模型/finish/insert_load.hpp'),script=sha(Path(__file__)),count=len(pairs),
       radius_mm=radius,lip_a=lip,shoulder=stop,before_223=first,intervention_to_253=second,original=sha(p),original_data=h['sha'],
       updated=sha(b/'trace.csv.poses'),earlier_state_equal=plan['steps'],unauthorized_reset_required=False)
    (v/'余隙/唇口记忆.json').write_text(json.dumps(out,indent=1)+'\n')
    print(first,second,stop)
if __name__=='__main__':assert __debug__;audit(*map(Path,sys.argv[1:3]))
