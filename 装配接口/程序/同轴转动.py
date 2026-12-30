"""Ground solver bench. The 3D thread, contacts, inertia and stops come from
the selected L or archival control build. Free body controlled by 5 actual keys or an ideal axial slide, no robot.
"""
from pathlib import Path
import numpy as np,json,sys,argparse,csv,os,ctypes as ct
import xml.etree.ElementTree as ET
import tempfile,subprocess as sp
from importlib import import_module
from 物理回读 import sdk,home,read,sha,Model,mj
def build(d,axial,cycle=False):
    nq=3 if axial else 9
    origins=read(d/'model_provenance.json')
    size=origins['source_nq']
    assert size in (24,30)
    if size==30:assert origins['registered_L']['unmodified_128_pair_check']
    with tempfile.TemporaryDirectory()as scratch:
        td=Path(scratch)
        header=d/'finish/plant.hpp';s=header.read_text()
        # Reuse these functions byte-for-byte. Only error reporting indexes
        # change in contact(), since play and spin are now dofs 1 and 2.
        added=s[s.index('    Pose sock,'):s.index('    Plant(mjModel*')]
        added+=s[s.index('    void add(Group g'):s.index('    void step(')]
        assert all(added.count('void '+name+'(')==1 for name in ['add','detail','solve','contact'])
        added=added.replace(f'd->qpos[{size-2}]','d->qpos[m->nq-2]').replace(f'd->qpos[{size-1}]','d->qpos[m->nq-1]')
        if size==30:
            # No finger assembly belongs to this independent jig. There is
            # therefore no hand/flange pair to compact before the solve.
            assert added.count('void solve(bool compact)')==1
        (td/'production.inc').write_text(added)
        for p in (d/'physics').glob('*.hpp'):
            if p.name=='coupling.hpp':
                raw=p.read_text()
                if origins.get('axial_bearing'):
                    # Optional post-step bearing report uses the play qpos.
                    assert raw.count(f'd->qpos[{size-2}]')==1
                    raw=raw.replace(f'd->qpos[{size-2}]','d->qpos[m->nq-2]')
                assert raw.count(f'm->nq!={size}')==(2 if origins.get('axial_bearing')else 1) and f'd->qpos[{size-1}]'not in raw
                (td/p.name).write_text(raw.replace(f'm->nq!={size}',f'm->nq!={nq}'))
            else:(td/p.name).symlink_to(p)
        # Quoted includes prefer the local directory. Make actual copies of
        # files that include the coupling header before compiling.
        for f in [*list((d/'physics').glob('*.cpp')),d/'physics/contact.hpp']:
            if (td/f.name).is_symlink():(td/f.name).unlink()
            (td/f.name).write_bytes(f.read_bytes())
        so=td/'bench.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-march=native','-fPIC','-shared',
            *(['-DJ35_L_SOURCE=1']if size==30 else []),str(Path(__file__).with_suffix('.cpp')),
            '-I'+str(td),'-I'+str(d/'finish'),'-I'+str(d/'control'),'-I'+str(sdk/'include'),
            str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
    f=lib.full_turn if cycle else lib.operate
    f.restype=ct.c_int;f.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_char_p]
    return f
def bench(folder,axial):
    src=ET.parse(folder/'data/grasp.xml').getroot()
    root=ET.Element('mujoco')
    for k in ['compiler','option']:root.append(src.find(k))
    if src.find('size')is not None:root.append(src.find('size'))
    if axial:
        w=ET.SubElement(root,'worldbody')
        def contact(b,name):
            # Identifiers for manually evaluated surfaces only. No collision mask.
            ET.SubElement(b,'geom',name=name,type='sphere',size='1',contype='0',conaffinity='0',mass='0')
        contact(w,'wall0')
        a=ET.SubElement(w,'body',name='instrumented_tool')
        ET.SubElement(a,'joint',type='slide',axis='0 0 1',name='core')
        orig=src.find('.//body[@name="instrumented_tool"]')
        a.append(orig.find('inertial'))
        for key in ('pilot','thread_bound'):contact(a,key)
        ring=orig.find('./body[@name="ring"]');b=ET.SubElement(a,'body',**ring.attrib)
        b.append(ring.find('inertial'))
        for j in ring.findall('./joint'):b.append(j)
        contact(b,'nut_bound')
    else:
        root.append(src.find('default'))
        meshes=ET.SubElement(root,'asset');w=ET.SubElement(root,'worldbody')
        for name in ('socket','instrumented_tool'):
            b=src.find('./worldbody/body[@name="'+name+'"]')
            b.set('pos','0 0 0');b.set('quat','1 0 0 0')
            w.append(b)
            for g in b.findall('.//geom'):
                meshes.append(src.find('./asset/mesh[@name="'+g.attrib['mesh']+'"]'))
    track=src.find('./tendon/fixed[@name="j599_face_phase"]')
    if track is not None:ET.SubElement(root,'tendon').append(track)
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    assert m.nq==(3 if axial else 9) and m.nv==(3 if axial else 8) and m.nu==0 and m.joint('spin').qposadr[0]==m.nq-1
    for j in range(m.ngeom):
        if m.geom(j).name.startswith(('wall','key','pilot')):
            m.geom_friction[j,0]=.32
            m.geom_solref[j,0]=.0012
            m.geom_solimp[j,:2]=[.998,.9999]
    return m
def run(folder,hzs,dest,axial,depth0=12.35,speed=1.55,damping=.030,stiffness=3.5):
    meta=read(folder/'model_provenance.json');key=meta['target']
    assert meta['source_nq']==24
    z=Model.from_build(meta)
    if z.sample:raise ValueError('Use 整圈转动.py for S3. A 42-degree window is too short to verify the reported catches.')
    sys.path.insert(0,str(z.model))
    D=import_module(('te38999' if z.te else 'j599')+'.dynamics')
    if not (np.isfinite([depth0,speed,damping,stiffness]).all() and speed>0 and stiffness>0 and damping>=0):raise ValueError('drive scalars')
    if any(h<=0 for h in hzs):raise ValueError('frequency')
    step=2*np.pi/68
    # Keep the B4 build's actual registration of the two sets of teeth.
    # Move the initial depth by less than half a tooth equivalent in mm to put the ring at a valley.
    zero=D.G.intervals(0)[1][1]+D.G.backlash*.5
    pitch=2*np.pi/z.L['count']
    phi=round((depth0-zero)/D.h/pitch)*pitch
    depth=zero+phi*D.h
    assert abs(depth-depth0)<.09 and D.G.signed(depth,phi)>0.
    go=build(folder,axial)
    asset=folder/'finish/socket.bin'
    assert sha(asset)==meta['thread']['out_sha']
    mode=('TE'if z.te else key+('_双侧' if 'valley'in meta else '_单侧'))
    if 'drift'in meta.get('valley',''):mode+='_低漂移'
    if 'tangential'in meta.get('valley','') or 'blade_history' in meta:mode+='_切向弹性'
    if axial:mode+='_理想轴'
    if 'thread_witness' in meta and dest==home/'验证/三维旋转':dest=home/'验证/逐牙/三维旋转'
    dest.mkdir(parents=True,exist_ok=True)
    rows=[];failures=[]
    for hz in hzs:
        for sign in (1,-1):
            # A penetration stop can interrupt contact setup before tune()
            # restores the temporary tendon. Always start from a fresh model.
            m=bench(folder,axial)
            m.opt.timestep=1./hz;d=mj.MjData(m)
            d.qpos[-2:]=[z.half,phi]
            d.qpos[0 if axial else 2]=-depth
            W=np.arange(round(hz*(.05+10.*step/speed)))/hz
            plan=np.column_stack([phi+sign*np.clip((W-.04)*speed,0.,step*10),np.full_like(W,stiffness),np.full_like(W,damping)])
            a=np.zeros((len(W),21));error=ct.create_string_buffer(256)
            alerts={}
            def collect(message):alerts[message]=alerts.get(message,0)+1
            previous=mj.get_mju_user_warning()
            mj.set_mju_user_warning(collect)
            try:count=go(m._address,d._address,os.fsencode(asset),len(W),plan.ctypes.data,a.ctypes.data,error)
            finally:mj.set_mju_user_warning(previous)
            if error.value or count!=len(W):
                failure=dict(direction='tighten'if sign>0 else 'loosen',hz=hz,solved_steps=count,
                    expected_steps=len(W),time_s=d.time,reason=error.value.decode(),warnings=alerts,configuration=d.qpos.tolist())
                print('stopped',key,failure,flush=True)
                if failure['reason'] not in ('unresolved thread penetration','unresolved triangle crossing'):raise RuntimeError(failure)
                failures.append(failure)
                continue
            assert np.isfinite(a).all() and a[:,7].max()==0. and a[:,8].max()==z.npairs
            w=a[(a[:,0]>=.04+1.8*step/speed)&(a[:,0]<.04+9.8*step/speed)]
            velocity=w[:,4]*sign;slow=abs(velocity)<.05*speed
            edge=np.diff(np.r_[False,slow,False].astype(int))
            durations=(np.where(edge==-1)[0]-np.where(edge==1)[0])/hz
            record=dict(model=mode,direction='tighten'if sign>0 else 'loosen',hz=hz,initial_D_mm=depth,phi0_rad=phi,
              handle_travel_deg=360*8/68,actual_travel_deg=np.degrees(sign*(w[-1,3]-w[0,3])),
              initial_depth_window_mm=w[0,1],final_depth_window_mm=w[-1,1],long_dwells=int(sum(durations>=.010)),
              longest_ms=max(durations,default=0.)*1000.,slow_fraction=slow.mean(),minimum_signed_speed=float(min(velocity)),
              torque_span_Nm=np.ptp(np.percentile(w[:,5],[5,95])),total_mesh_steps=len(a),
              max_thread_force_N=max(a[:,6]),mean_thread_force_N=w[:,6].mean(),deepest_intersection_um=-min(0.,min(a[:,9]))*1000.,
              max_lateral_mm=float(a[:,17].max()),max_tilt_deg=float(np.degrees(a[:,18].max())),max_key_load_N=float(a[:,19].max()),line_warnings=sum(alerts.values()),warning_types=' | '.join(alerts),max_contact_pairs=int(a[:,8].max()),min_contact_pairs=int(w[:,8].min()),cap_N=float(a[:,7].max()))
            rows.append(record)
            if hz==max(hzs):
                np.savetxt(dest/(mode+'_'+record['direction']+'.csv'),a[::max(1,hz//1920)],delimiter=',',fmt='%.10g',comments='',
                  header='t_s,depth_mm,setback_mm,angle_rad,speed_rad_s,drive_Nm,thread_N,shoulder_N,active_pairs,min_thread_gap_mm,thread_points,detent_N,thrust_N,seal_N,clip_N,shield_N,core_yaw_rad,lateral_mm,tilt_rad,guide_N,relative_rad')
            print(key,hz,sign,round(depth,6),record['long_dwells'],round(record['longest_ms'],3),
                  round(record['actual_travel_deg'],4),round(record['torque_span_Nm'],6),round(record['deepest_intersection_um'],4),alerts,flush=True)
            with (dest/(mode+'.csv')).open('w',encoding='utf-8-sig')as f:
                u=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');u.writeheader();u.writerows(rows)
    rec=dict(stopped=failures,nq=m.nq,description='ideal axial guide'if axial else'6 DOF plug, 2 DOF ring. Guide mu 0.32',mass_kg=m.body_mass.tolist(),handle_deg=360*8/68,speed_rad_s=speed,
        stiffness_Nm_rad=stiffness,damping_Nms_rad=damping,requested_depth_mm=depth0,files={f:sha(folder/f)for f in ['physics/coupling.hpp','finish/plant.hpp','physics/mate_tables.hpp','finish/socket.bin','data/grasp.xml']})
    (dest/(mode+'.json')).write_text(json.dumps(rec,indent=2))
    if failures:raise SystemExit(2)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path);p.add_argument('--hz',type=int,nargs='+',default=[15360,30720])
    p.add_argument('--out',type=Path,default=home/'验证/三维旋转')
    p.add_argument('--axial',action='store_true')
    p.add_argument('--depth',type=float,default=12.35,help='starting depth in mm, adjusted to nearest indexed gear position')
    p.add_argument('--speed',type=float,default=1.55,help='handle rate in rad/s')
    p.add_argument('--damping',type=float,default=.030,help='handle damping in N m s/rad')
    p.add_argument('--stiffness',type=float,default=3.5,help='handle stiffness in N m/rad')
    u=p.parse_args()
    if (u.depth,u.speed,u.damping,u.stiffness)!=(12.35,1.55,.030,3.5) and u.out==home/'验证/三维旋转':
        p.error('choose --out for an alternative handle history')
    run(u.build.resolve(),u.hz,u.out.resolve(),u.axial,u.depth,u.speed,u.damping,u.stiffness)
