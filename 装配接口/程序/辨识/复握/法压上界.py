"""Contact-resolved upper envelope using two archived normal-load
moments per finger. No pinch increase, aperture optimization, or dynamic
rollout. The measured trajectory determines normal loads and locations.
The envelope need not be realizable by a joint command or a sticking grip.
"""
from pathlib import Path
import sys,math,json,csv
import numpy as np,mujoco as mj
from 槽边传力 import sha,read,table
here=Path(__file__).resolve().parent
def article(z,tag):
    tool=z/'记录'/tag;f=tool/'start/live.mjb'
    assert sha(f)==read(tool/'manifest.json')['start/live.mjb']
    m=mj.MjModel.from_binary_path(str(f))
    assert m.body(26).name=='ring'
    ids=(m.geom_contype|m.geom_conaffinity)>0
    hand=(10<=m.geom_bodyid)&(m.geom_bodyid<=23)&ids
    ring=(m.geom_bodyid==26)&ids
    assert m.npair==0 and np.all(m.geom_condim[ring|hand]==3)and m.opt.cone==mj.mjtCone.mjCONE_ELLIPTIC
    assert np.all(m.geom_priority[ring|hand]==0)and np.all(m.geom_friction[ring,0]==.45)and np.all(m.geom_friction[hand,0]<=.45)
    return dict(mesh=sha(f),friction=.45,friction_cone='elliptic',condim=3,explicit_pairs=0,ring_count=int(ring.sum()),hand_count=int(hand.sum()),
        ring_friction=float(m.geom_friction[ring,0].max()),hand_friction=float(m.geom_friction[hand,0].max()))
def study(p,k,key,tag,article,writer):
    ledger=table(p/'trace.csv.forces')
    phases=[x for x in ledger if int(x['index'])>=0]
    step=sum(int(x['steps'])for x in phases if int(x['index'])<k)
    b=next(x for x in phases if int(x['index'])==k)
    assert int(b['act'])==6
    n=int(b['steps'])
    def block(name,w,typ='<f8'):
        q=np.memmap(p/name,typ,'r').reshape(-1,w)
        assert len(q)==sum(int(x['steps'])for x in phases)
        return np.array(q[step:step+n],dtype=float)
    f=block('2.f64',22)
    c=block('digits.f32.contact',30,'<f4')[:,:27].reshape(-1,3,9)[:,::-1]
    s=block('digits.f32.split',24,'<f4').reshape(-1,3,8)[:,::-1]
    # Block if any non-ring surface carries load. The pressure and radius
    # ledger otherwise includes all bodies of the part, not just the ring.
    N=f[:,[17,11,5]]
    assert np.array_equal(N,f[:,[16,10,4]]) and not np.any(f[:,[21,15,9]])
    assert not (p/'digits.f32.fixture').stat().st_size
    mu=article['friction']
    assert np.max(abs(s[:,:,5]-mu*N))<2.e-6
    assert np.max(s[:,:,4]-s[:,:,5])<1.e-4 and np.all(N>=0)
    g=-s[:,:,2];shear=-s[:,:,3];m=f[:,[20,14,8]]*.001
    assert np.max(abs(g+shear-m))<1.e-6
    z=c[:,:,1]*.001
    # Each pair (sum N*r, sum N*n.g) is a sum of 2D forward-cone vectors.
    # The reverse triangle inequality gives a relaxed bound on the sum
    # of their perpendicular contributions, even with multiple contacts.
    # Inflate the stored float32 moments by a full ulp before the square root.
    e=np.finfo(np.float32).eps
    G=np.maximum(0.,abs(g)*(1-e));Z=z*(1+e)
    assert np.min(Z-G)>-1.e-9
    friction=mu*np.sqrt(np.maximum(0.,Z*Z-G*G))
    cap=g+abs(g)*e+friction
    over=float(np.max(m-cap));assert over<2.e-6
    rms=np.linalg.norm(np.maximum(0.,N),axis=1)
    slip=c[:,:,7].sum(1)/np.maximum(1.e-7,N.sum(1))
    # Resolve moment components for each time-aligned interval. No
    # independent component peaks are added to form a single torque.
    def smooth(a):return (np.r_[0.,np.cumsum(a)][768:]-np.r_[0.,np.cumsum(a)][:-768])/768
    upper=cap.sum(1);torque=m.sum(1)
    low=smooth(torque);high=smooth(upper)
    def summary(i,stop=None):
        end=i+768 if stop is None else stop
        sl=slice(i,end)
        return dict(first=step+i,steps=end-i,t0=float(f[i,0]-1/7680.),elapsed=(end-i)/7680.,
              measured_Nm=float(torque[sl].mean()),normal_Nm=float(g[sl].sum(1).mean()),shear_Nm=float(shear[sl].sum(1).mean()),
              relaxed_Nm=float(upper[sl].mean()),upper_F123_Nm=cap[sl].mean(0).tolist(),actual_F123_Nm=m[sl].mean(0).tolist(),
              normal_sum_N=float(N[sl].sum(1).mean()),peak_N=f[sl][:,[19,13,7]].max(0).tolist(),
              slip_mm_s=float(slip[sl].mean()),ring_deg=math.degrees(float(f[end-1,3]-(f[i-1,3]if i else float(b['spin0'])))),
              n_contacts=float(s[sl,:,7].sum(1).mean()))
    sample_pts=range(0,n-767,192)
    rows=[summary(t)for t in sample_pts]
    for q in rows:writer.writerow([key,k,*[q[t]for t in ['first','t0','measured_Nm','normal_Nm','shear_Nm','relaxed_Nm','normal_sum_N','slip_mm_s','ring_deg','n_contacts']],max(q['peak_N'])])
    lanes=[]
    if key=='随环限转':
        for t0 in [356.35,356.45,356.55,356.65,356.75,356.85,356.95,357.2,357.6]:
            a=int(np.searchsorted(f[:,0],t0-.05));assert a+768<=n
            lanes.append(summary(a))
    peak=summary(int(np.argmax(low)));hard=summary(int(np.argmax(high)))
    print(key,k,round(peak['measured_Nm'],4),'then',round(peak['relaxed_Nm'],4),'uppermax',round(hard['relaxed_Nm'],4),
         'final',round(float(high[-1]),4),flush=True)
    return dict(plant=tag,case=key,action=k,steps=n,start=step,actual_max100=peak,bound_max100=hard,end100=summary(n-768),
        overrun_Nm=over,frames=lanes,windows=n-767,whole=summary(0,n),
        files={k:sha(p/k) for k in ['trace.csv.forces','2.f64','digits.f32.split','digits.f32.contact','digits.f32.fixture']})
def main(z,v):
    d=z/'新策略';e=d/'终检版'
    tasks=[('前期肩握',d/'连续/C_L01/sequence',133),('未修正回握',e/'静置/C/C_L01',133),('随环回握',d/'随环复位/C/C_L01',133),
           ('合力换算',d/'合力输入/project/C/C_L01',133),('随环限转',d/'随环驱动/C/C_L01',133),
           ('双指对槽',e/'对槽同姿/replay/TE_L09',223),('保持参考',e/'对槽同姿/carry/TE_L09',223),('第二次复握',e/'对槽同姿/follow/TE_L09',238)]
    a={t:article(z,t)for t in ['C_L01','TE_L09']}
    out=v/'合力';tmp=out/'法压上界.csv'
    with tmp.with_suffix('.part').open('w')as g:
        w=csv.writer(g,lineterminator='\n');w.writerow('group action start time measured_Nm normal_Nm shear_Nm relaxed_Nm normal_load_N slip_mm_s ring_deg contacts peak_N'.split())
        records=[study(p,i,x,t,a[t],w)for x,p,i in tasks for t in [('C_L01'if p.name=='sequence'else p.name)]]
    tmp.with_suffix('.part').replace(tmp)
    record=dict(scored=False,controller_input=False,fixed_load=True,program=sha(Path(__file__)),version=mj.__version__,
        measure=sha(d/'随环复位/C/模型/physics/pressure.hpp'),model=a,cases=records,table=sha(tmp),units='N, mm, N m, deg, s',stride=192,window=768)
    tmp.with_suffix('.json').write_text(json.dumps(record,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
