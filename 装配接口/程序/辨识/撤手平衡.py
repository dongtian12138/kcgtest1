"""End-of-hold audit. Use measured simulation forces, not guessed thrust,
in two separate balances. No internal forces are available to a controller.
Forces in N and moments in N mm about the socket lip in the socket frame.
The axial and inertial checks are diagnostics, not pass criteria."""
import json,os,csv,sys,math,argparse
from pathlib import Path
import numpy as np,mujoco as mj
from 整程 import read,sha
def matrix(p,k):return np.memmap(p,'<f8','r').reshape(-1,k)
def last_row(path):
    with path.open('rb')as f:
        h=f.readline().decode('utf-8')
        f.seek(-min(path.stat().st_size,32768),2)
        y=f.read().splitlines()[-1].decode()
    header=next(csv.reader([h]));values=next(csv.reader([y]))
    assert len(header)==len(values)==len(set(header))
    return {k:float(v)for k,v in zip(header,values)}
def check(model,r,ev):
    f=r/'finish';meter=r.with_name(r.name+'-meter')
    result=read(r/'result.json');hold=result['hold'];assert hold['steps']==23040
    hashes=read(r/'manifest.json')
    for k in ['result.json','input.json','start/live.mjb','finish/carry.npz','finish/trajectory.csv','finish/trajectory.csv.poses','finish/m2_steps.f64','finish/request.json']:
        assert sha(r/k)==hashes[k],k
    meta=read(model/'model_provenance.json')
    assert meta['prestep_axial']['closing_friction']and sha(model/'model_provenance.json')==read(meter/'registration.json')['model']
    sub=read(f/'request.json')['sub'];assert sub==4
    for name,h in read(r/'input.json')['source'].items():assert sha(model/name)==h,name
    datum=last_row(f/'trajectory.csv');p=matrix(f/'trajectory.csv.poses',31)
    y=matrix(f/'m2_steps.f64',18);digits=matrix(meter/'2.f64',22)
    assert sha(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
    assert len(p)==len(y)==len(digits)
    dt=1./(1920*sub)
    assert np.max(abs(np.diff(p[-3:,0])-dt))<1.e-11
    assert abs(datum['t']-p[-1,0])<1.e-6 and abs(y[-1,16]+datum['item_z'])<1.e-7
    assert np.max(abs(p[-1,1:]-np.array([datum['q'+str(i)]for i in range(30)])))<1.e-7
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'))
    e=mj.MjData(m)
    with np.load(f/'carry.npz',allow_pickle=False)as z:
        mj.mj_setState(m,e,z['live'],mj.mjtState.mjSTATE_INTEGRATION)
        wire=z['wire'].copy()
    assert np.array_equal(e.qpos,p[-1,1:]) and e.time==p[-1,0]
    external=e.xfrc_applied.copy()*.001
    # Reconstruct the PRE-integrator rotation and the body COM. Do not
    # recompute contacts or loads. Acceleration from two adjacent velocities.
    pre=mj.MjData(m);pre.mocap_pos[:]=e.mocap_pos;pre.mocap_quat[:]=e.mocap_quat
    pre.qpos[:]=p[-2,1:];pre.time=p[-2,0]
    mj.mj_differentiatePos(m,pre.qvel,dt,p[-3,1:],p[-2,1:])
    pre.qacc[:]=(e.qvel-pre.qvel)/dt
    derived=np.empty(m.nv)
    mj.mj_differentiatePos(m,derived,dt,p[-2,1:],p[-1,1:])
    mj.mj_kinematics(m,pre);mj.mj_comPos(m,pre);mj.mj_comVel(m,pre)
    inertial=np.empty(m.nv);mj.mj_rne(m,pre,1,inertial)
    b=pre.body('socket');R=b.xmat.reshape(3,3);origin=b.xpos
    object_id=m.body('instrumented_tool').id;ring=m.body('ring').id
    assert m.body_dofadr[object_id]==21 and m.body_dofadr[ring]==27
    def point(x):return R.T@(x-origin)
    bar=pre.body(object_id);nut=pre.body(ring)
    axis=R.T@nut.xmat.reshape(3,3)[:,2];z=R.T@bar.xmat.reshape(3,3)[:,2]
    assert np.max(abs(axis+z))<1.e-9
    assert np.max(abs(point(bar.xpos)-[datum['item_'+i]for i in 'xyz']))<1.e-7
    assert np.max(abs(point(nut.xpos)-[datum['nut_'+i]for i in 'xyz']))<1.e-7
    vecs={};normal={};groups=('body','ring','guide','thread','stop','band','seal','bore','clip','thrust','pawl')
    for tag in groups:
        vecs[tag]=np.array([datum[tag+'_'+k+c]for k in ('f','m')for c in 'xyz'])
        normal[tag]=datum[tag+'_normal']
    for tag,i in [('barrel',object_id),('ring',ring)]:
        lever=point(pre.body(i).xipos)
        force=R.T@external[i,:3]
        vecs['applied_'+tag]=np.r_[force,R.T@external[i,3:]+np.cross(lever,force)]
        gravity=R.T@m.opt.gravity*(.001*m.body_mass[i])
        vecs['weight_'+tag]=np.r_[gravity,np.cross(lever,gravity)]
    fields=None
    if (r/'orbit.json').exists():
        assert sha(r/'orbit.json')==hashes['orbit.json']and sha(r/'harness.json')==hashes['harness.json']
        assert not m.opt.gravity.any()and wire[91]==1. and pre.time>=wire[5]
        orbit=read(r/'orbit.json');rate=orbit['rate_rad_s'];rad=orbit['radius_m']
        mu=orbit['GM_m3s2'];ug=9.80665e-6
        assert abs(rate*rate-mu/rad**3)<1.e-16 and abs(np.max(abs(e.qfrc_applied[21:])))<1.e-7
        u=pre.time*math.tau
        hi=math.sqrt(.5*(40.**2-3.138**2))
        base_acc=ug*np.array([hi*math.sin(.25*u+.53)-.50,
            hi*(math.sin(.87*u+1.08)+math.sin(1.65*u+2.17)),
            3.138*math.sqrt(2.)*math.sin(.1*u)+hi*math.sin(1.30*u+.92)])
        # Independent vector evaluation. The Earth center is on the
        # negative local z axis. Use expm1 to avoid cancellation.
        om=np.array([0.,rate,0.]);up=np.array([0.,0.,1.])
        fields=dict(program_source=sha(model/'physics/orbit.hpp'),params=hashes['orbit.json'],
                    reference='socket lip axes, N and N mm',evaluation_time_s=pre.time,remaining_gravity=m.opt.gravity.copy())
        for obj,label in [(object_id,'barrel'),(ring,'ring')]:
            vel=np.zeros(6);mj.mj_objectVelocity(m,pre,mj.mjtObj.mjOBJ_BODY,obj,vel,0)
            w=vel[:3];v=vel[3:]*.001;x=pre.xipos[obj]*.001;mass=m.body_mass[obj]
            dr=math.expm1(-1.5*math.log1p(2.*x[2]/rad+(x@x)/(rad*rad)))
            gravity=-mu/rad**3*((1.+dr)*x+rad*dr*up)
            acceleration=gravity-np.cross(om,np.cross(om,x))-2.*np.cross(om,v)-base_acc
            U=pre.ximat[obj].reshape(3,3);I=U@np.diag(m.body_inertia[obj])@U.T
            correction=np.cross(w,I@om)+np.cross(om,I@(w+om))-I@np.cross(w,om)
            moment=(3.*mu/rad**3*np.cross(up,I@up)-correction)*.001
            force=R.T@(mass*acceleration)
            fields[label+'_field']=np.r_[force,R.T@moment+np.cross(point(pre.body(obj).xipos),force)]
        fields['cable_on_barrel']=vecs['applied_barrel']-fields['barrel_field']
        fields['ring_field_error']=fields['ring_field']-vecs['applied_ring']
        assert np.max(abs(fields['ring_field_error']))<1.e-8,fields
    else:assert wire[91]==0.
    # For the free barrel coordinates the tooth and thrust coupling is
    # internal. For the sleeve coordinates the same internal transmission
    # enters once, on the sleeve, and is not added to the full external load.
    rows=('body','ring','guide','thread','stop','band','seal','bore','clip','applied_barrel','applied_ring')
    spin=('ring','thread','pawl','thrust','applied_ring')
    total=sum(vecs[g]for g in rows)
    sleeve=sum(vecs[g]for g in spin)
    def wrench_projection(w,id):
        torque=np.zeros(m.nv)
        mj.mj_applyFT(m,pre,(R@w[:3])*1000.,(R@w[3:])*1000.,origin,id,torque)
        return torque
    g=wrench_projection(total,object_id)+wrench_projection(sleeve,ring)-wrench_projection(sleeve,object_id)
    static=total+vecs['weight_barrel']+vecs['weight_ring']
    ring_static=sleeve+vecs['weight_ring']
    def proj(w):
        return [float(w[:3]@axis),float((w[3:]-np.cross(point(nut.xpos),w[:3]))@axis)]
    err=(g+e.qfrc_applied-inertial)[21:]*.001
    stop_gap=15.0114*z[2]+point(bar.xpos)[2]-19.335*np.linalg.norm(z[:2])
    edge_gap=14.605+point(bar.xpos)[2]-17.530755*np.linalg.norm(z[:2])
    # For this model the contact coordinate of the annular seal is
    # D - r dot tilt in the socket plane. Keep its gap separate from
    # the 128 local interface seal cells.
    assert abs(datum['thread_normal']-y[-1,9])<1.e-6 and abs(datum['stop_normal']-y[-1,10])<1.e-6
    assert abs(datum['seal_normal']-y[-1,14])<1.e-6
    last=y[-23040:];hand=digits[-23040:]
    assert np.all(np.isfinite(last)) and np.isfinite(err).all()
    base=dict(name=r.name,trial=sha(r/'manifest.json'),source=sha(model/'model_provenance.json'),result=sha(r/'result.json'),
        status=result['outcome'],program=sha(Path(__file__)),start_s=p[-2,0],end_s=p[-1,0],
        meter=sha(meter/'2.f64'),pose=hashes['finish/trajectory.csv.poses'],trace=hashes['finish/trajectory.csv'],
        state=hashes['finish/carry.npz'],spin_axis=axis,normal_N=normal,wrench_at_lip=vecs,
        entire_loads=rows,sleeve_loads=spin,static_whole_residual=static,static_ring_axial_and_spin=proj(ring_static),
        gauge_velocity_error=np.abs(derived-e.qvel)[21:],dynamic_residual=err,terminal_depth=-point(bar.xpos)[2],
        min_rim_gap_mm=stop_gap,min_annulus_gap_mm=edge_gap,tilt_deg=np.degrees(np.arccos(np.clip(z[2],-1.,1.))),
        residual_lead_deg=max(0.,stop_gap)*360./7.62,retained_steps=len(last),
        hand_on_connector=int(np.sum(np.max(hand[:,[4,10,16]],axis=1)>0.)),
        hand_on_flange=int(np.sum(np.max(hand[:,[9,15,21]],axis=1)>0.)),
        end_stop_N=[last[:,10].min(),last[:,10].max()],end_seal_N=[last[:,14].min(),last[:,14].max()],
        loaded_group_min=int(last[:,13].min()),rescored=False,
        field_decomposition=fields,coordinates='static = socket lip; dynamic = world translation, free body local rotation, slide and spin',
        note='Applied loads include wire and any station field. Wrenches about socket origin in socket axes. Static residuals include gravity. Dynamic residual order is free xyz, free rotation xyz, slide, spin. N and N mm. Do not equate relative rotation to wrist command.')
    dst=ev/'末态力平衡';dst.mkdir(parents=True,exist_ok=True)
    (dst/(r.name+'.json')).write_text(json.dumps(base,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
    print(r.name,round(stop_gap,6),round(edge_gap,6),'static',np.round(static,6),'ring',np.round(proj(ring_static),6),'dynamic',np.round(err,6),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('trial',type=Path);p.add_argument('evidence',type=Path)
    a=p.parse_args();check(a.model.resolve(),a.trial.resolve(),a.evidence.resolve())
