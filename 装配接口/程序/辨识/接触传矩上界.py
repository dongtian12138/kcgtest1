"""A fixed-pose screen using measured KCG contact geometry.

No dynamics are advanced. The bound maximizes useful torque plus the axial
assist credited by a sliding, centered, raising thread. It intentionally
relaxes overall force balance and uses the nominal motoring saturation.
A finite result is conditional on adequate force closure at this exact pose,
point friction, static drives, forces confined to this set and the loaded
raising flank. It is not a real-machine torque or safety limit.
"""
from pathlib import Path
import argparse,json,csv,time,math,sys
import numpy as np,mujoco as mj
from 整程 import sha,read,base
result=base/'验证/L定版/快速筛查'
def read_csv(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def coeff(n,b,g,mu):
    """Find lambda such that (g-lambda*b).F<=0 for every force in the cone."""
    nb=float(b@n);ng=float(g@n)
    bt=b-n*nb;gt=g-n*ng
    # Strictly positive drive work for every nonzero force is sufficient
    # for this simple closed-form dual. Do not silently discard failures.
    if nb<=mu*np.linalg.norm(bt)+1.e-12:return None
    if ng+mu*np.linalg.norm(gt)<=0.:return 0.
    a=nb*nb-mu**2*(bt@bt)
    off=ng*nb-mu**2*(bt@gt);c=ng*ng-mu*mu*(gt@gt)
    v=(off+math.sqrt(max(0.,off*off-a*c)))/a
    v+=1.e-10
    w=g-v*b
    slack=float(w@n+mu*np.linalg.norm(w-n*(w@n)))
    if not (-1.e-8<slack<=1.e-14 and v>0.):return None
    return float(v)
def sample(model,d,pose,raw,step,k):
    d.qpos[:]=pose[step-1,1:];mj.mj_fwdPosition(model,d)
    tool=model.body('instrumented_tool').id;ring=model.body('ring').id
    axis=d.xmat[ring].reshape(3,3)[:,2];origin=d.xpos[ring];joints=(9,13,18)
    expected=raw[step,[5,11,17]]>0.
    stops=any(d.efc_type[v]==mj.mjtConstraint.mjCNSTR_LIMIT_JOINT and 7<=int(d.efc_id[v])<21 for v in range(d.nefc))
    outside=bool(np.any(raw[step,[9,15,21]]>0.))
    contacts=[[]for _ in joints];labels=[set()for _ in joints];mixed=False;unresolved=False
    for contact in d.contact:
        a,b=contact.geom;A,B=model.geom_bodyid[[a,b]]
        if A in (ring,tool):sign=-1.;used,obj,other=B,A,a
        elif B in (ring,tool):sign=1.;used,obj,other=A,B,b
        else:
            if A in range(9,24)or B in range(9,24):outside=True
            continue
        if used not in range(9,24):
            if used in range(1,25):unresolved=True
            continue
        if obj!=ring:
            mixed=True
            continue
        owners=[i for i,j in enumerate(joints)if used in model.jnt_bodyid[j:j+3]]
        if len(owners)!=1 or contact.dim!=3 or contact.friction[0]!=contact.friction[1]:unresolved=True;continue
        i=owners[0];j=joints[i]
        x=contact.pos;N=sign*contact.frame[:3];mu=contact.friction[0]
        aj=d.xanchor[j];bj=d.xanchor[j+1];u=d.xaxis[j]
        c=d.site_xpos[model.eq_obj1id[i]];rod=d.xpos[model.jnt_bodyid[j+2]];cd=c-rod
        gamma=-float(u@np.cross(c-aj,cd))/float(u@np.cross(c-bj,cd))
        jac=np.cross(u,x-aj)
        if used==model.jnt_bodyid[j+1]:jac+=gamma*np.cross(u,x-bj)
        if used==model.jnt_bodyid[j+2]:
            ratio=u@np.cross(cd,np.cross(u,bj-aj)+(1.+gamma)*np.cross(u,c-bj))/(cd@cd)
            jac=ratio*np.cross(u,x-rod)
        drive=jac*.001
        torque=np.cross(axis,x-origin)*.001
        combined=torque+k*axis
        labels[i].add(model.geom(other).name)
        contacts[i].append((coeff(N,drive,combined,mu),coeff(N,drive,torque,mu)))
    if not all(expected):reason='not loaded on all three'
    elif not all(contacts):reason='unmatched contact set'
    elif stops:reason='joint stop reaction not excluded'
    elif outside:reason='possible non-sleeve hand support'
    elif mixed or np.any(raw[step,[4,10,16]]-raw[step,[5,11,17]]>1.e-8):reason='additional barrel reaction'
    elif unresolved:reason='unresolved contact'
    else:reason=None
    def maximum(index):
        if reason or any(t[index] is None for terms in contacts for t in terms):return None
        return sum(3.888*max(t[index]for t in terms)for terms in contacts)
    credit=maximum(0);torque=maximum(1)
    if not reason and credit is None:reason='dual not certified'
    return dict(step=step,ts=float(raw[step,0]),contacts=sum(map(len,contacts)),primary_faces=[' '.join(sorted(s))for s in labels[::-1]],
       observed_Nm=float(raw[step,[8,14,20]].sum()*.001),torque_upper_Nm=torque,credit_upper_Nm=credit,reason=reason)
def solve(trial):
    tag=trial.name;variant=tag.split('_')[0];h=read(result/'原记录'/(tag+'.json'))
    assert h['manifest']==sha(trial/'manifest.json')
    if not h['turns']or variant not in ('C','TE'):return
    meta=read(trial/'manifest.json');f=trial/'finish'
    for path in ['start/live.mjb','start/carry.npz','finish/trajectory.csv.forces','finish/trajectory.csv.poses']:
        assert sha(trial/path)==meta[path]
    path=trial.with_name(tag+'-meter')/'2.f64';assert h['ring_meter']==sha(path)
    pose=np.memmap(f/'trajectory.csv.poses','<f8','r').reshape(-1,31)
    raw=np.memmap(path,'<f8','r').reshape(-1,22);assert len(pose)==len(raw)
    m=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'));d=mj.MjData(m)
    with np.load(trial/'start/carry.npz',allow_pickle=False)as z:mj.mj_setState(m,d,z['live'],mj.mjtState.mjSTATE_INTEGRATION)
    assert m.nq==30 and [m.joint(i).name for i in (9,13,18)]==['f1j2','f2j1','f3j2']
    m.opt.timestep=1./7680.
    costs=read_csv(result/'轴对称转矩.csv')
    scale,=[v for v in costs if v['model']==variant and float(v['G_MPa'])==1. and float(v['mu_thread'])==.12]
    k=float(scale['axial_credit_m']);nominal=float(scale['mean_phase_Nm'])
    diary=[a for a in read_csv(f/'trajectory.csv.forces')if int(a['index'])>=0]
    slow=read_csv(base/'验证/三次/慢速载荷'/(variant+'.csv'))
    grid=np.array([float(v['mm'])for v in slow])
    average=np.array([float(v['effort_at_mean_lock_Nm'])for v in slow])
    phases=np.array([[float(v['lock_with_washer_'+a+'_Nmm']) for a in ['min','mean','max']]for v in slow])
    local=average[:,None]+.001*(phases-phases[:,1:2])
    metal=trial/'finish/m2_steps.f64';assert sha(metal)==meta['finish/m2_steps.f64']
    contacts_log=np.memmap(metal,'<f8','r').reshape(-1,18)
    records=[]
    for turn in h['turns'][-3:]:
        i=turn['turn']
        start=sum(int(v['steps'])for v in diary if int(v['index'])<i)
        end=start+turn['steps']
        tm=raw[start:end,8]+raw[start:end,14]+raw[start:end,20]
        lead=int(np.argmax(tm))
        # Pre-register 33 equally spaced poses and both near the actual
        # maximum and in the middle of the strongest sustained interval.
        ids=set(map(int,np.linspace(start,end-1,33)))|{start+lead}
        if len(tm)>=768:
            running=np.r_[0.,np.cumsum(tm)]
            channel=running[768:]-running[:-768]
            ids.add(start+int(np.argmax(channel))+384)
        trialdata=[sample(m,d,pose,raw,j,k)for j in sorted(ids)if j>0]
        for v in trialdata:
            depth=contacts_log[v['step'],16]
            v['reference_depth_mm']=depth
            v['effort_at_depth_Nm']=[float(np.interp(depth,grid,c))for c in local.T]if grid[0]<=depth<=grid[-1]else None
            if (trial/'cable_hand.f64').stat().st_size:
                v['reason']='hand cable reaction not excluded'
                v['credit_upper_Nm']=v['torque_upper_Nm']=None
        approved=[v['credit_upper_Nm']for v in trialdata if v['credit_upper_Nm']is not None]
        records.append(dict(turn=i,rows=trialdata,reference=nominal,certified=len(approved),examined=len(trialdata),
             below_reference=sum(v<nominal for v in approved),max_certified=max(approved)if approved else None))
    evidence=dict(tag=tag,sha_inputs=sha(result/'原记录'/(tag+'.json')),reference_table=sha(result/'轴对称转矩.csv'),
       source=sha(Path(__file__)),poses=meta['finish/trajectory.csv.poses'],model=meta['start/live.mjb'],rows=records,
       scope='Frozen pose and contact set. Ideal massless four-bar with the nominal static drive and Coulomb contacts. Gravity on the fingers, inertia and extra support excluded. Uses neither a 30 N cut-off nor a hardware-limit inference. No dynamic re-scoring.')
    out=result/'静力抽查';out.mkdir(parents=True,exist_ok=True)
    (out/(tag+'.json')).write_text(json.dumps(evidence,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    for v in records:
        print(tag,v['turn'],v['examined'],v['certified'],v['below_reference'],v['max_certified'],v['rows'][len(v['rows'])//2]['primary_faces'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    t=time.perf_counter()
    for name in sys.argv[1:]:solve(Path(name).resolve())
    print('time including verification s',round(time.perf_counter()-t,3))
