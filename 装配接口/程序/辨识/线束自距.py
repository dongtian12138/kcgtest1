"""Tighten only the documented self-distance lower bound. Treat the L
controller and the registered all-component clearance result as immutable."""
import csv,numpy as np,os,sys,json,subprocess as sp,ctypes as c,tempfile,argparse
from pathlib import Path
from 整程 import sha,read
def check(trial,out):
    meta=read(trial/'manifest.json');base=read(trial/'clearance.json');u=read(trial/'harness.json')
    assert u['nodes']==33 and u['core_count']==32 and u['radius_mm']==3.5
    for f in ('harness.f64','harness.json','finish/carry.npz','clearance.json'):assert sha(trial/f)==meta[f]
    w=np.memmap(trial/'harness.f64','<f8','r').reshape(-1,240)
    assert len(w)==base['cover_samples']and np.all(np.diff(w[:,0])>0.)
    with np.load(trial/'finish/carry.npz')as a:wire=a['wire']
    L=np.r_[np.full(12,.0125),np.full(20,.02)]
    end=np.cumsum(np.vstack((wire[44:47],L[:,None]*wire[96:1120].reshape(32,32)[:,[2,5,8]])),axis=0)*1.e3
    assert np.isclose(wire[37],u['fan_radius_mm'])and wire[38]==25. and wire[86]==len(w)
    x=w[:,32:131].reshape(-1,33,3)
    motion=np.r_[1000*w[1:,8],max(1000*wire[85],np.max(np.linalg.norm(x[-1]-end,axis=1)))]+1.e-5
    for i in range(0,len(x)-1,4096):
        m=x[i:i+4097]
        assert np.max(abs(np.linalg.norm(np.diff(m,axis=1),axis=2)-1000*L[None,:]))<1.e-7
        assert np.all(np.linalg.norm(np.diff(m,axis=0),axis=-1).max(axis=1)<=motion[i:i+len(m)-1])
    src=Path(__file__).with_suffix('.cpp');z=np.zeros((len(x),24))
    with tempfile.TemporaryDirectory()as folder:
        f=Path(folder)/'distance.so'
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',src,'-o',f],check=True)
        fn=c.CDLL(str(f)).clearance;fn.restype=c.c_int
        fn.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_void_p,c.c_double,c.c_double,c.c_void_p]
        assert fn(w.ctypes.data,len(w),240,motion.ctypes.data,u['radius_mm'],u['fan_radius_mm'],z.ctypes.data)==0
    assert np.isfinite(z).all()
    def summary(v,key,pairs):
        assert np.all(v[:,1]<=v[:,2])and np.all(v[:,0]<=v[:,1])
        h=int(v[:,0].argmin());a,b=map(int,v[h,3:5]);assert b>=a+3
        s,t=v[h,5:7];X=(1-s)*x[h,a]+s*x[h,a+1];Y=(1-t)*x[h,b]+t*x[h,b+1]
        return dict(previous_lower_mm=(base['cable_all'][key]-u['radius_mm'])if key else None,pair_checks=pairs*len(x),
           saved_anchor_lower_mm=float(v[:,1].min()),saved_anchor_upper_mm=float(v[:,2].min()),
           physical_envelope_lower_mm=v[h,0],unresolved_intervals=int(np.count_nonzero(v[:,0]<=0)),
           max_bracket_width_mm=float(v[:,7].max()),frame=h,sample_time_s=w[h,0],motion_bound_mm=motion[h],
           link_a=a,link_b=b,at_a=s,at_b=t,witness_centreline_mm=float(np.linalg.norm(X-Y)))
    d=dict(name=trial.name,input=sha(trial/'input.json'),run=sha(trial/'manifest.json'),harness=meta['harness.f64'],
           clearance=meta['clearance.json'],python=sha(Path(__file__)),cpp=sha(src),radius_mm=u['radius_mm'],
           fan_radius_mm=u['fan_radius_mm'],anchors=len(x),frequency=240,original_limiting=base['limiting'],
           original_all_lower_mm=base['cable_reserve_mm'],self_distance=summary(z[:,:8],'self',435),
           fan_return=summary(z[:,8:16],'fan_return',52),fan_included=summary(z[:,16:24],None,435),
           scope='Non-neighbouring segment pairs only. Motion bounds cover integrated samples. No change to the survey or controller result.')
    out.mkdir(parents=True,exist_ok=True)
    (out/(trial.name+'.json')).write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(trial.name,len(x),base['limiting'],d['original_all_lower_mm'],d['self_distance']['physical_envelope_lower_mm'],d['fan_return']['physical_envelope_lower_mm'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trial',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();check(a.trial.resolve(),a.out.resolve())
