"""Retrospective comparison at fixed shoulder registration. The conditional
lead sensitivity is descriptive only and has no feedback to the controller."""
from pathlib import Path
import csv,json,sys,hashlib,math
import numpy as np
here=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open()as f:return list(csv.DictReader(f))
def avg(x,n=768):
    s=np.cumsum(np.concatenate((np.zeros((1,)+x.shape[1:]),x)),axis=0)
    return (s[n:]-s[:-n])/n
def calc(p,k,ev):
    r=read(p/'run.json');assert not r['warnings']
    q=read(p/'policy.json');g=read(p.parent/'plan.json')
    assert not q['scored']and g['lib']==q['lib']==sha(p.parent/'probe.so')
    assert q['first']==130 and g['patched']==sha(p.parent/'probe.cpp')
    full=table(p/'trace.csv.forces');a={int(v['index']):v for v in full}
    steps=sum(int(v['steps'])for v in full)
    start=sum(int(v['steps'])for v in full if int(v['index'])<133)
    assert start==73765
    end=start+int(a[133]['steps'])
    blocks={}
    for name,size,number in [('2.f64',8,22),('thread.f64',8,18),('digits.f32',4,24),('digits.f32.split',4,24),
                       ('trace.csv.poses',8,31),('pressure.f64',8,12),('bearing.f64',8,9),('trace.csv.mesh',8,4)]:
        d=np.memmap(p/name,dtype='<f'+str(size),mode='r').reshape(-1,number)
        assert len(d)==steps,(name,len(d),steps)
        blocks[name]=dict(data=sha(p/name),prefix=hashlib.sha256(d[:start].tobytes()).hexdigest(),n=number)
    f=np.memmap(p/'2.f64','<f8',mode='r').reshape(-1,22)
    x=np.memmap(p/'thread.f64','<f8',mode='r').reshape(-1,18)
    z=np.memmap(p/'digits.f32.split','<f4',mode='r').reshape(-1,3,8).astype(float)[:,::-1]
    forces=np.memmap(p/'digits.f32','<f4',mode='r').reshape(-1,24)[:,15:].copy().reshape(-1,3,3).astype(float)[:,::-1]
    assert np.max(abs(np.linalg.norm(forces,axis=-1)-f[:,[19,13,7]]))<1.e-5
    info=np.fromfile(p/'digits.f32.fixture','<f8').reshape(-1,18)
    net=np.zeros_like(forces);normal=np.zeros(forces.shape[:2])
    u=info[:,0].astype(int);i=2-info[:,3].astype(int)
    np.add.at(net,(u,i),info[:,15:18]);np.add.at(normal,(u,i),info[:,4])
    assert np.max(abs(normal-f[:,[21,15,9]]))<1e-7
    F=np.linalg.norm(forces+net,axis=-1)
    # z uses the body axis. The positive ring axis points into the socket.
    S=-z[:,:,0:2].sum(axis=1)
    T=-z[:,:,2:4].sum(axis=1)
    assert np.max(abs(T.sum(1)-f[:,[20,14,8]].sum(axis=1)*.001))<1.e-6
    assert np.allclose(f[:,1],1/7680,rtol=1e-12,atol=1e-15)
    active=np.all(f[:,[17,11,5]]>0,axis=1)&~(normal>0).any(axis=1)
    V=np.column_stack([S.sum(1),S,T.sum(1),T,T.sum(1)+k*S.sum(1),F,active,x[:,9],x[:,10]])
    labels='ring_axial_N axial_normal_N axial_friction_N torque_Nm normal_torque_Nm friction_torque_Nm equivalent_Nm F1_N F2_N F3_N all_three_fraction thread_N stop_N'.split()
    def metrics(x):return dict(zip(labels,x.tolist(),strict=True))
    mean=avg(V[start:end]);pivot=int(mean[:,3].argmax());tip=int(mean[:,6].argmax())
    obs=table(p/'trace.csv.policy');turn,=[t for t in obs if t['record']=='turn'and int(t['index'])==133]
    assert abs(x[start,16]-float(a[133]['depth0']))<1e-6
    b=next((q for q in full if q['index']=='138'),None)
    m=read(ev/'动作'/('C_L01_'+p.name+'.json'))['turn']
    assert abs(mean[pivot,3]-m['peak_100ms_Nm'])<1.e-6
    progress=float(b['depth1'])-float(a[133]['depth0'])if b else None
    assert progress==m['feed_after_open_mm']
    alarms=[t for t in table(p/'trace.csv.events')if int(t['event'])>0]
    return dict(duration_s=(end-start)/7680,distinct=p.name,policy=q,ledger=blocks,shared_steps=start,steps=steps,
        press_file=sha(p/'digits.f32.fixture'),guard=sha(p/'trace.csv.guard'),sensor=sha(p/'trace.csv.sensing'),
        actual_turn=metrics(V[start:end].mean(0)),torque_window=metrics(mean[pivot]),highest_effective_window=metrics(mean[tip]),
        torque_window_first_step=start+pivot,effective_window_first_step=start+tip,alarm=alarms,decision=r['decision'],
        flange_steps=int((normal>0).any(axis=1).sum()),start_mm=float(x[start,16]),retained_mm=progress,
        retained_after_mm=float(b['depth1'])if b else None,pre_release_stop_max_N=float(x[start:,10].max()),
        wrist_deg=float(turn['wrist_deg']),nut_deg=m['spin_deg'],finger_max_N=F[start:].max(0).tolist(),
        turn_peak_N=F[start:end].max(0).tolist(),turn_100ms_N=mean[:,7:10].max(0).tolist(),
        event=sha(p/'trace.csv.events'),motion=sha(p/'trace.csv.policy'),force=sha(p/'trace.csv.forces'),
        lower_bound_steps=int((~active[start:end]).sum()),max_single_over30_s=float(np.any(F[start:]>30,axis=1).sum()/7680),
        action_receipt=sha(ev/'动作'/('C_L01_'+p.name+'.json')))
def test(folder,ev):
    out=ev/'轴助';pre=read(out/'登记.json');rows=[]
    assert pre['build']==sha(folder/'plan.json')
    s=read(ev/'定轴力/C_L01.json');k=s['equivalent_arm_m'];assert k>0
    for name in ['shoulder5','shoulder21']:
        case=folder/name
        assert sha(case/'source/finish/trajectory.csv.at_130')==pre['reference']['station']
        assert sha(case/'source/finish/trajectory.csv.at_130.registers')==pre['memory']
        rows.append(calc(case,k,ev))
    a,b=rows
    assert a['policy']==pre['reference'] and a['shared_steps']==b['shared_steps']==pre['shared_min']
    assert b['policy']==dict(a['policy'],trial='shoulder21',press=pre['changed_command_N'])
    for name,q in a['ledger'].items():assert q['prefix']==b['ledger'][name]['prefix'],name
    hold=all(t['retained_mm']is not None for t in rows)
    gain=hold and b['retained_mm']>a['retained_mm'] and not b['alarm'] and not b['flange_steps']
    rec=dict(case=pre['case'],scored=False,program=sha(Path(__file__)),registration=sha(out/'登记.json'),
             condition=sha(ev/'定轴力/C_L01.json'),k=k,tests=rows,retain_for_review=gain)
    (out/'同握轴助.json').write_text(json.dumps(rec,indent=1,allow_nan=False)+'\n')
    for t in rows:print(t['distinct'],*(round(t['actual_turn'][m],4)for m in ['ring_axial_N','torque_Nm','equivalent_Nm']),t['retained_mm'],t['finger_max_N'],t['alarm'],t['flange_steps'])
if __name__=='__main__':
    assert __debug__;test(*map(Path,sys.argv[1:3]))
