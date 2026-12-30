"""Independent reconstruction of the B4 line twist and torsional reaction,
using only the tool poses. Do not replace an arm control or a force record.
"""
from pathlib import Path
import argparse,numpy as np,math,json,csv
import mujoco as mj
from 峰值 import digest,read
base=Path(__file__).resolve().parents[1]
def step_z(q,previous):
    # Right-invariant rotation vector. Use the shorter quaternion branch.
    a=np.vstack([previous[None],q[:-1]])
    c=(a*q).sum(1);v=a[:,0,None]*q[:,1:]-q[:,0,None]*a[:,1:]-np.cross(a[:,1:],q[:,1:])
    size=np.linalg.norm(v,axis=1);assert np.max(abs(size**2+c**2-1.))<1.e-8
    return np.sign(c)*v[:,2]*2*np.arctan2(size,abs(c))/np.maximum(size,1.e-30)
def collect(p,save=None,series=False):
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    j=m.joint('payload').qposadr[0]+4;assert m.nq==24 and j==19
    assert int(m.joint('payload').bodyid[0])==m.body('instrumented_tool').id
    meter=read(p.with_name(p.name+'-meter')/'summary.json');r=read(p/'result.json')
    assert meter['evidence_sha']==digest(p/'result.json')
    with np.load(p/'pickup/coordinates.npz',allow_pickle=False)as z:
        all_pre=np.vstack([z['stage_'+str(i)] for i in range(len(z.files))])
    with np.load(p/'pickup/state.npz',allow_pickle=False)as z:w=z['wire']
    with np.load(p/'start/carry.npz',allow_pickle=False)as z:
        state=z['live'][:25].copy();entry_end=z['wire']
    assert np.array_equal(w[:8],entry_end[:8])
    start=np.load(p/'start/poses.npy',mmap_mode='r',allow_pickle=False)
    with np.load(p/'start/tap.npz',allow_pickle=False)as z:t=dict(zip(z['columns'],z['values'].T))
    n=t['step'].astype(int)-1
    stages=[('transfer',all_pre,0.,np.arange(len(all_pre)),all_pre[:,27],all_pre[:,28]),
            ('entry',start,start[0,0],n,t['wire_radians'],t['wire_torque'])]
    if 'finish' in meter['stages']:
        tail=p/'finish'
        q=np.memmap(tail/'trajectory.csv.poses','<f8','r').reshape(-1,25)
        with (tail/'trajectory.csv').open()as fp:cols=fp.readline().strip().split(',')
        line=np.loadtxt(tail/'trajectory.csv',delimiter=',',skiprows=1,usecols=[cols.index(h)for h in ['t','twist','line']],ndmin=2)
        n=np.rint((line[:,0]-state[0])*meter['stages']['finish']['Hz']).astype(int)-1
        stages.append(('finish',q,state[0],n,line[:,1],line[:,2]))
    prev=all_pre[0,j:j+4].copy();theta=0.;records=[];stream=[]
    peak=0.
    for tag,z,t0,selection,expected_t,expected_m in stages:
        spec=meter['stages'][tag];hz=spec['Hz']
        assert len(z)==spec['steps']and min(selection)>=0 and max(selection)<len(z)
        records_t=np.empty(len(z));records_m=np.empty(len(z))
        checked=0;work=0.;loss=0.;spring=0.;peak_v=0.
        for left in range(0,len(z),32768):
            right=min(len(z),left+32768);indices=np.arange(left,right)
            if tag=='finish':
                vs=z[indices-1,j:j+4]
                if left==0:vs[0]=state[j:j+4]
                times=z[left:right,0]-1./hz
            else:vs=z[left:right,j:j+4];times=z[left:right,0]
            assert np.max(abs(times-t0-indices/hz))<2.e-6
            delta=step_z(vs,prev);prev=vs[-1].copy()
            pos=theta+np.cumsum(delta);theta=float(pos[-1]);peak_v=max(peak_v,float(np.max(abs(delta))*hz))
            ramp=np.clip((times-w[5])/max(.02,w[6]),0.,1.)
            force=ramp*(-w[3]*(pos-w[7])-w[4]*delta*hz)
            records_t[left:right]=pos;records_m[left:right]=force
            # After ramp-up check W + dU = -(c/dt + k/2) * sum(dphi^2).
            mask=ramp==1.;checked+=int(mask.sum())
            if mask.any():
                v0=pos[mask]-delta[mask]-w[7];v1=pos[mask]-w[7]
                work+=.001*float(force[mask]@delta[mask])
                spring+=.0005*w[3]*float(v1[-1]**2-v0[0]**2)
                loss+=.001*(w[4]*hz+.5*w[3])*float(delta[mask]@delta[mask])
        e=float(abs(records_t[selection]-expected_t).max())
        u=float(abs(records_m[selection]-expected_m).max())
        peak=max(peak,float(abs(records_t).max()))
        if tag!='finish':
            handoff=w if tag=='transfer'else entry_end
            assert abs(theta-handoff[8])<1.e-6 and abs(peak-handoff[9])<1.e-6,(tag,theta,peak,handoff[8:10])
        rec=dict(phase=tag,hz=hz,steps=len(z),comparisons=len(selection),peak_deg=math.degrees(float(abs(records_t).max())),
                 max_torque_Nmm=float(abs(records_m).max()),max_speed_rad_s=peak_v,clocked_error_rad=e,clocked_error_Nmm=u,
                 at_full_load_steps=checked,work_J=work,elastic_change_J=float(spring),loss_J=float(loss),
                 balance_error_J=float(abs(work+spring+loss)),force_trace=spec['file_sha256'])
        print(tag,len(selection),e,u,rec['balance_error_J'],flush=True)
        assert e<1.e-6 and u<1.e-4 and rec['balance_error_J']<1.e-9 and loss>=0.
        records.append(rec)
        if series:stream.append((t0,hz,records_t,records_m))
    top=math.degrees(peak)
    if r.get('cable_peak_deg')is not None:assert abs(r['cable_peak_deg']-top)<1.e-5,(r['cable_peak_deg'],top)
    report=dict(trial=p.name,result=meter['evidence_sha'],world_force_N=w[:3].tolist(),ramp_start_s=w[5],ramp_duration_s=w[6],
             torsional_k_Nmm_rad=w[3],viscous_Nmm_s_rad=w[4],free_rad=w[7],maximum_deg=top,records=records)
    if save:
        save.mkdir(parents=True,exist_ok=True)
        (save/(p.name+'.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return report,stream
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=base/'验证/平衡/线束')
    a=p.parse_args()
    for f in a.runs:print(f.name,collect(f,a.out)[0]['maximum_deg'])
