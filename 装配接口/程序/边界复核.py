"""Falsification fixture for the mesh contact *reduction* at a loaded thread.
Move the reporting sectors relative to the nut. No geometry or physical input
is rotated and the contact guard, material tables and servo law are unchanged.
"""
import argparse,csv,hashlib,json,os,tempfile,time,sys
from pathlib import Path
import numpy as np
from 同轴转动 import build,bench,mj,ct,home,sha,read,Model
sys.path.insert(0,str(home.parent/'J599-S3/模型'))
from j599.dynamics import S,h,start_angle
def sector_copy(src,d,phase):
    for k in ('physics','control','data'):(d/k).symlink_to(src/k,target_is_directory=True)
    f=d/'finish';f.mkdir()
    for p in (src/'finish').iterdir():
        if p.name=='surface.hpp':
            s=p.read_text()
            if phase:
                old='int idx=int((std::atan2(u.p.y,u.p.x)+3.141592653589793)*(12./(2.*3.141592653589793)));'
                assert s.count(old)==2
                s=s.replace(old,f'int idx=int(std::fmod(std::atan2(u.p.y,u.p.x)+3.141592653589793+{np.radians(phase)},2.*3.141592653589793)*(12./(2.*3.141592653589793)));')
            (f/p.name).write_text(s)
        elif p.is_file():(f/p.name).symlink_to(p)
def run(src,out,phase=0.,axial=False,hz=7680):
    meta=read(src/'model_provenance.json');model=Model.from_build(meta);name=model.variant
    if not (0<=phase<30 and model.npairs==128 and meta['source_nq']==24):raise ValueError('fixture setup')
    assert meta['metal_law']['forecast_um']==20
    group='incident'if 'incident_support' in meta else 'sector'
    key=f"{name}_{group}_{'axis' if axial else 'free'}_{phase:g}_{hz}".replace('.','p')
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='j35phase')as scratch:
        d=Path(scratch);sector_copy(src,d,phase)
        solve=build(d,axial,True)
        m=bench(d,axial);m.opt.timestep=1/hz;live=mj.MjData(m)
        # A common prealigned pose on the working flank with a 0.4 um gap.
        A,B=225.,266.;phi=start_angle()+np.radians(A)
        pos=S['shoulder']+(np.radians(A)-2*np.pi)*h+.0004
        live.qpos[-2:]=[.5,phi];live.qpos[0 if axial else 2]=-pos
        t=(np.arange(round((.19+np.radians(B-A)/1.55)*hz))+.5)/hz
        u=np.zeros((len(t),7));u[:,3]=3500.;u[:,4]=phi+np.clip((t-.055)*1.55,0,np.radians(B-A)+.15)
        u[:,5]=30.;u[:,6]=.075
        q=np.zeros((len(t),28));err=ct.create_string_buffer(256)
        alerts={};prev=mj.get_mju_user_warning()
        def warn(message):alerts[message]=alerts.get(message,0)+1
        mj.set_mju_user_warning(warn)
        try:cnt=solve(m._address,live._address,os.fsencode(d/'finish/socket.bin'),len(t),u.ctypes.data,q.ctypes.data,err)
        finally:mj.set_mju_user_warning(prev)
        if err.value or alerts or cnt!=len(t):raise RuntimeError(key,err.value,alerts,cnt,len(t))
        assert np.isfinite(q).all()and np.all(q[:,21]==q[:,24])and np.all(q[:,21]==q[:,25])
        assert q[:,8].min()==128 and q[:,7].max()==0.
        assert sha(src/'finish/socket.bin')==meta['thread']['out_sha']
        surf=sha(d/'finish/surface.hpp')
    a=np.degrees(q[:,3]-start_angle())
    slow=abs(q[:,4])<.05*1.55
    ed=np.diff(np.r_[False,slow,False].astype(int))
    # Keep the whole record including initial torque take-up and the end.
    # A dwell that begins outside 226..266 degrees is labeled separately.
    events=[dict(start_deg=a[i],ms=(j-i)*1000./hz,within=bool(226<a[i]<266),from_s=q[i,0],end_s=q[j-1,0],
               fallback=int(np.count_nonzero(q[i:j,23])))for i,j in zip(np.flatnonzero(ed==1),np.flatnonzero(ed==-1)) if (j-i)*1000>=10*hz]
    active=(a>226)&(a<266)
    assert a[-1]>266 and active.any()
    r=dict(case=key,model=name,method=group,phase_deg=phase,hz=hz,axial=axial,evaluation_deg=[226,266],events=events,
        full_travel_deg=a[-1]-a[0],steps=len(q),fallback_steps=int(np.count_nonzero(q[:,23])),
        dwell_count=sum(e['within']for e in events),peak_N=max(q[:,6]),peak_in_motion_N=max(q[active,6]),
        torque_in_motion_Nm=max(q[active,5]),min_speed_rad_s=min(q[active,4]),min_gap_mm=min(q[:,9]),
        mesh=meta['thread']['out_sha'],law=meta['law']['sha256'],surface=surf,source=sha(src/'model_provenance.json'),
        command_sha=hashlib.sha256(u.tobytes()).hexdigest(),raw_sha=hashlib.sha256(q.tobytes()).hexdigest())
    (out/(key+'.json')).write_text(json.dumps(r,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n')
    subset=np.r_[np.arange(0,len(q),max(1,hz//2000)),np.flatnonzero(q[:,23]>0),np.argmin(q[:,9]),np.argmax(q[:,6])]
    ix=np.unique(subset)
    np.savetxt(out/(key+'.csv'),np.c_[a[ix],q[ix][:,[0,4,5,6,9,10,21,22,23]]],fmt='%.9g',comments='',delimiter=',',
        header='angle_deg,time_s,omega_rad_s,drive_Nm,thread_N,gap_mm,n_threads,triangle_pairs,added,fallback')
    print(key,r['fallback_steps'],r['dwell_count'],round(r['peak_N'],3),[round(e['start_deg'],2)for e in events if e['within']],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('build',type=Path);p.add_argument('--axis',action='store_true')
    p.add_argument('--phase',nargs='+',type=float,default=[0.,7.5,15.,22.5]);p.add_argument('--hz',type=int,default=7680)
    p.add_argument('--out',type=Path,default=home/'验证/跨界/边界旋转')
    a=p.parse_args()
    for phase in a.phase:run(a.build.resolve(),a.out,phase,a.axis,a.hz)
