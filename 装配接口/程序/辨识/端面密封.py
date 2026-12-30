"""Independently bound the outer seal and shoulder approach in every
pre-integration pose. Separate the 128 lip loads from the outer ring. A
per-patch lookup is a reference input, not an observed finger force."""
from pathlib import Path
import csv,json,os,sys,re,argparse,hashlib,math
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
from 整程 import read,sha,base
sys.path.insert(0,str(base))
from 接口几何 import Model
def check(b,r,proof):
    f=r/'finish';record=read(r/'manifest.json');note=read(r.with_name(r.name+'-meter')/'registration.json')
    mass=read(b/'model_provenance.json');z=Model.from_build(mass)
    assert note['model']==sha(b/'model_provenance.json')
    inp=read(r/'input.json')
    for name in ['finish/trajectory.csv.poses','finish/m2_steps.f64','start/live.mjb','start/carry.npz']:
        assert sha(r/name)==record[name]
    law=b/'physics/mate_tables.hpp';assert sha(law)==inp['source']['physics/mate_tables.hpp']
    file=b/'finish/plant.hpp';assert sha(file)==inp['source']['finish/plant.hpp']
    insert=b/'finish/insert_load.hpp'
    assert sha(insert)==inp['source']['finish/insert_load.hpp']
    cxx=insert.read_text();text=file.read_text()
    assert all(q in cxx for q in ['i<128','i<48','g_ring*at(annulus','g_lip*at(lip','if(s>=shoulder)reversed[i]=true;','if(s<lip0)reversed[i]=false;'])
    assert '19.335*std::cos(a)'in text and '19.335*std::sin(a)'in text
    values={}
    with law.open()as stream:
        for line in stream:
            a=re.search(r'^inline constexpr double (\w+) = ([-.e+0-9]+);',line)
            if a:values[a[1]]=float(a[2])
            if 'double lipi ='in line:break
    ring_radius,ring0,shoulder,lip_a,lip0,mod,ring_mod=(values[k]for k in ['seal_radius','annulus0','shoulder','lip_a','lip0','g_lip','g_ring'])
    lip=z.model/'力学'/('lip_'+z.tag+'.csv');outer=z.model/'力学/seal_ring.csv';positions=z.model/'contacts.csv'
    liptable=np.loadtxt(lip,delimiter=',',skiprows=1);edges=np.loadtxt(outer,delimiter=',',skiprows=1)
    xy=np.loadtxt(positions,delimiter=',',skiprows=1,usecols=(3,4))
    assert xy.shape==(128,2) and len(liptable)>1 and len(edges)>1
    assert np.hypot(xy[:,0],xy[:,1]).max()<15
    # The assembly interface re-samples the two independent CSV laws.
    def resample(table,n):
        grid=np.linspace(table[0,0],table[-1,0],n)
        return np.column_stack([grid,*[np.interp(grid,table[:,0],q) for q in table[:,1:].T]])
    liptable=resample(liptable,len(liptable));edges=resample(edges,401)
    assert abs(values['annulusi']*(edges[1,0]-edges[0,0])-1)<1.e-9
    assert abs(values['lipi']*(liptable[1,0]-liptable[0,0])-1)<1.e-9
    assert abs(liptable[0,0]-lip0)<1e-9 and abs(edges[0,0]-ring0)<1e-9
    m=mj.MjModel.from_binary_path(str(r/'start/live.mjb'));state=mj.MjData(m)
    with np.load(r/'start/carry.npz')as q:mj.mj_setState(m,state,q['live'],mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_kinematics(m,state)
    o=state.body('socket').xpos.copy();axis=state.body('socket').xmat.reshape(3,3)[:,2].copy()
    assert m.joint('payload').qposadr[0]==21
    poses=np.memmap(f/'trajectory.csv.poses','<f8','r').reshape(-1,31)
    y=np.memmap(f/'m2_steps.f64','<f8','r').reshape(-1,18)
    assert len(poses)==len(y) and len(poses)
    n=len(y);ref0=np.r_[0.,state.qpos].reshape(1,-1)
    def block(i,j):
        q=poses[i-1:j-1]if i else np.concatenate([ref0,poses[:j-1]])
        Z=axis@Rotation.from_quat(q[:,[26,27,28,25]]).as_matrix()
        D=-(q[:,22:25]-o)@axis
        assert np.max(abs(y[i:j,16]-D))<1.e-8
        return D,Z,q[:,29]
    watches={}
    def add(i,kind):
        if i>=0 and i<n:watches.setdefault(int(i),[]).append(kind)
    add(y[:,14].argmax(),'max_seal');add(y[:,16].argmax(),'deepest');add(n-1,'last')
    if y[:,10].max()>0:add(np.argmax(y[:,10]>0),'first_shoulder')
    if y[:,13].max()==128:add(np.argmax(y[:,13]==128),'first_full')
    if (f/'trajectory.csv.events').is_file():
        with (f/'trajectory.csv.events').open()as stream:
            for e in csv.DictReader(stream):
                if int(e['event'])>0:add(int(e['step'])-1,'alarm_'+e['index'])
    # Project the entire front annulus on the socket axis. Neither this
    # calculation nor the red stripe is an input to the controller.
    ring_radius_max=z.S['ring_out']
    red_rear=max(z.S['band_red'])
    front=z.S['ring_front']
    band_count=unseated_count=0;first_band_step=None;max_shadow=-np.inf
    peak_ring=-np.inf;peak_stop=-np.inf;outer_possible=0;only_lips=0;peak_exterior=0
    stop_angles=np.arange(32)*(np.pi/16.)
    shoulder_xy=19.335*np.c_[np.cos(stop_angles),np.sin(stop_angles)]
    stop_active=0;station_min=np.inf;active_lower=np.inf;correction=0.
    angles=np.pi/24*(.5+np.arange(48));ann_xy=np.c_[np.cos(angles),np.sin(angles)]*ring_radius
    seen=[];open_history=np.zeros(128,dtype=bool);starting=0
    for stop in sorted(set(watches)|{n-1}):
        for i in range(starting,stop+1,8192):
            j=min(i+8192,stop+1);D,Z,play=block(i,j)
            radius=np.hypot(Z[:,0],Z[:,1])
            edge=D+(play-z.half-front)*Z[:,2]
            minimum=edge-ring_radius_max*radius-red_rear
            crossed=minimum>=0
            max_shadow=max(max_shadow,float(minimum.max()))
            if first_band_step is None and np.any(crossed):first_band_step=i+int(np.argmax(crossed))
            band_count+=int(crossed.sum())
            unseated_count+=int(np.count_nonzero(crossed&(y[i:j,10]<=0)))
            envelope=D+ring_radius*radius
            peak_ring=max(float(envelope.max()),peak_ring)
            # Conserve both the transverse offset and the axial coordinate
            # of the shoulder circle when tilting a connector. The radius
            # alone does not describe the projection of z = shoulder.
            exact_gap=shoulder*Z[:,2]-D-19.335*radius
            peak_stop=max(float(shoulder-np.min(exact_gap)),peak_stop)
            active=D>13.8
            if active.any():
                stop_active+=int(active.sum())
                tiny=shoulder*Z[active,2]-D[active]+np.min(Z[active,:2]@shoulder_xy.T,axis=1)
                assert np.all(tiny>=exact_gap[active]-1.e-10)
                assert np.all(tiny<=exact_gap[active]+19.335*radius[active]*(1.-np.cos(np.pi/32))+1.e-10)
                station_min=min(station_min,float(tiny.min()))
                active_lower=min(active_lower,float(exact_gap[active].min()))
                correction=max(correction,float(np.max(shoulder*(1.-Z[active,2]))))
            q=~((D>13.8)&(envelope>=ring0))
            outer_possible+=int(np.sum(~q))
            only_lips+=int(np.sum(q&(y[i:j,14]>0.)))
            if q.any():peak_exterior=max(peak_exterior,float(np.max(y[i:j,14][q])))
            # For each lip track its last loading/unloading transition
            # from the measured trajectory, rather than taking velocity sign.
            # No lip can enter the reversed branch while every shoulder
            # point is open. For each local s, s <= D + a*(1-cos)
            # + 15*sin < shoulder - gap because a < shoulder and
            # 15 < 19.335. Keep the exact branch test near equality.
            assert lip_a<shoulder
            if open_history.any() or (exact_gap.min()<=1.e-8 and D.max()+15*radius.max()+lip_a*(1-Z[:,2].min())>=lip0):
                v=D[:,None]+lip_a*(1-Z[:,2:3])-Z[:,:2]@xy.T
                gate=(v>=shoulder)|(v<lip0)|(D[:,None]<=13.4)
                p=gate.any(axis=0);sel=np.flatnonzero(p)
                if len(sel):
                    last=len(D)-1-np.argmax(gate[::-1],axis=0)[p]
                    open_history[p]=(D[last]>13.4)&(v[last,sel]>=shoulder)
        if stop in watches:
            depth=D[-1];zrow=Z[-1]
            s=depth+lip_a*(1-zrow[2])-xy@zrow[:2]
            vals=np.where(open_history,np.interp(s,liptable[:,0],liptable[:,3],left=0.),np.interp(s,liptable[:,0],liptable[:,1],left=0.))*mod
            lateral=depth-ann_xy@zrow[:2]
            circum=np.interp(lateral,edges[:,0],edges[:,1],left=0.)*ring_mod/48
            seen.append(dict(reasons=watches[stop],step=stop,t_s=poses[stop,0],body_mm=depth,
                 annulus_deepest_mm=lateral.max(),annulus_gap_mm=ring0-lateral.max(),
                 min_metal_axial_gap_mm=shoulder*zrow[2]-depth-19.335*radius[-1],
                 min_station_axial_gap_mm=shoulder*zrow[2]-depth+np.min(shoulder_xy@zrow[:2]),tilt_deg=np.rad2deg(np.arctan2(radius[-1],zrow[2])),
                 red_edge_clearance_mm=minimum[-1],axial_play_mm=play[-1],
                 units_loaded=int(y[stop,13]),active_lips=int(np.count_nonzero(vals)),reversed_lips=int(open_history.sum()),
                 lip_reference_N=float(vals.sum()),lip_abs_reference_N=float(abs(vals).sum()),annulus_reference_N=float(circum.sum()),
                 solved_seal_normal_sum_N=y[stop,14],solved_thread_normal_sum_N=y[stop,9],solved_stop_normal_sum_N=y[stop,10]))
        starting=stop+1
    report=dict(name=r.name,model=note['model'],program=sha(Path(__file__)),step_input=record['finish/m2_steps.f64'],
        input=sha(r/'input.json'),source_result=sha(r/'result.json'),nominal_lip_threshold_mm=lip0,annulus_mm=ring0,shoulder_mm=shoulder,
        lip=sha(lip),ring=sha(outer),positions=sha(positions),lip_MPa=mod,ring_MPa=ring_mod,
        red_projected=dict(deep_boundary_mm=red_rear,front_mm=front,edge_radius_bound_mm=ring_radius_max,
            first_step=first_band_step,first_s=poses[first_band_step,0] if first_band_step is not None else None,
            total_steps=band_count,steps_without_stop=unseated_count,peak_min_overlap_mm=max_shadow,
            visible_assessment=False,criterion='Conservative axial projection only. Not camera or torque-test evidence.'),
        physical_steps=n,upper_annulus_depth_mm=peak_ring,upper_shoulder_depth_mm=peak_stop,
        projection=dict(defined_on='pre-step poses',active_above_mm=13.8,stations=32,active_steps=stop_active,
            minimum_on_ring_mm=active_lower if stop_active else None,
            minimum_station_mm=station_min if stop_active else None,max_tilt_correction_mm=correction),
        outer_possible_steps=outer_possible,
        lip_seal_only_steps=only_lips,peak_solved_in_exclusive_lip_steps_N=peak_exterior,observations=seen,
        interpretation='Geometric upper bound around the entire rim. Reference loads use tabulated values before constraint solution. Do not add them to the recorded forces.')
    proof.mkdir(exist_ok=True,parents=True);p=proof/(r.name+'.json')
    p.with_suffix('.part').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    p.with_suffix('.part').replace(p)
    print(r.name,n,round(peak_ring,6),outer_possible,round(peak_exterior,5),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','trial','proof'):p.add_argument(name,type=Path)
    a=p.parse_args();check(a.model.resolve(),a.trial.resolve(),a.proof.resolve())
