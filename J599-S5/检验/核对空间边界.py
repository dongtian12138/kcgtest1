"""Inspect the active near/remote implementation and the recorded trajectories.
Check conservative projection tests, actual replayed candidates and the guards'
scope separately. Intersections of undeformed meshes are not physical loads.
"""
from pathlib import Path
import numpy as np,math,csv,json,argparse,hashlib
from 空间边界 import root,V,read,sha,verify,archived
base=root/'验证'
def spans(mask):return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def write(path,data):
 with path.open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def projections(a):
 # Poses measured in the fixed receptacle coordinates. Compare the world
 # projections of the inlet (cad s=1.5494 ... 5.88) with BB [-9.116,-.254].
 w,x,y,z=a[:,79:83].T
 assert np.max(abs(w*w+x*x+y*y+z*z-1))<1e-9
 c=1.-2*(x*x+y*y);ex=2*(x*z+w*y);ey=2*(y*z-w*x);tilt=np.hypot(ex,ey)
 q=a[:,2]-.525
 r=np.hypot(a[:,77]+q*ex,a[:,78]+q*ey)
 low=-a[:,1]+q*c+np.minimum(2.0744*c,6.405*c)-22.2*tilt
 high=-a[:,1]+q*c+np.maximum(2.0744*c,6.405*c)+22.2*tilt
 inner=21.0693*math.cos(math.pi/720)*np.abs(c)-6.405*tilt-r
 outer=r-22.20-6.405*tilt
 reach=np.hypot(a[:,77],a[:,78])
 return np.maximum.reduce([inner-20.5359,outer-20.5359,low+.254,-9.116-high])-.020,reach
def verify_bounds():
    with np.load(root/'模型/表面/J599_contact.npz',allow_pickle=False)as geo:
        for n in ['core','band','rear_stop','snap_ring']:
            a=geo[n+'_v'];assert max(np.linalg.norm(a[:,:2],axis=1))<=24. and min(a[:,2])>=0. and max(a[:,2])<=31.
        for n in ['socket','flange']:
            a=geo[n+'_v'];assert abs(a[:,:2]).max()<=23.+1.e-6
    with (root/'装配/A/finish/socket.bin').open('rb')as f:
        n,m=np.fromfile(f,'<i4',2);v=np.fromfile(f,'<f8',3*n).reshape(-1,3)
        assert max(np.hypot(*v[:,:2].T))<20.5359001 and min(v[:,2])>=-9.1160001 and max(v[:,2])<=-.2539999
def check_all(dest):
 verify_bounds();tests=[];tails=[]
 for k in 'ABC':
    verified=verify(k);assert verified['sleeve_rim']['segments']==720
    f=base/f'三维/{k}_联编.json'
    for name,digest in read(f)['input_sha'].items():assert sha(root/'装配'/k/name)==digest
    for hz in ([3840,7680,15360]if k=='A'else [7680]):
        nm=k+'_'+str(hz);f=base/f'三维/{nm}.npz'
        a=np.load(f,allow_pickle=False)['trace'];distance,off=projections(a)
        assert off.max()<math.hypot(31,24)+math.hypot(23,23)
        phases=np.flatnonzero(distance<=0.)
        save=dict(case=k,hz=hz,steps=len(a),max_off_axis_mm=max(off),necessary_broadphase_samples=len(phases),
            replay_steps=0,positive_added_contacts=0,unchanged=False)
        # For 3840 Hz the last segment includes an actual broad-phase test;
        # the 15360 Hz high-resolution check never calls the add-on pair.
        p=V/f'{nm}_近场.npz'
        if p.is_file():
            q=read(p.with_suffix('.json'));s=np.load(p,allow_pickle=False)
            assert q['identical'] and q['ref_sha']==sha(f)
            assert q['active_sha']==sha(root/f'装配/{k}/finish/plant.hpp')
            b=s['trace'];assert np.array_equal(b,a[-len(b):])
            assert not len(phases) or min(phases)>=len(a)-len(b)
            assert not q['positive_samples']
            save.update(replay_steps=len(b),positive_added_contacts=q['positive_samples'],unchanged=True)
        else:
            assert len(phases)==0;save['unchanged']=True
        tests.append(save)
        f=base/f'退出/{nm}_原驱动.npz'
        if not f.is_file():
            assert hz==3840 and not read(base/f'三维/{nm}.json')['withdrawn'];continue
        z=np.load(f,allow_pickle=False);b=z['trace'];q=read(f.with_suffix('.json'))
        assert q['program']==sha(root/'检验/原驱动尾段.py')
        assert q['main']==sha(base/f'三维/{nm}.npz') and q['trace_sha']==hashlib.sha256(b.tobytes()).hexdigest()
        assert len(a)+len(b)==round(hz*10.368)
        assert abs(b[0,0]-a[-1,0]-1/hz)<1e-8 and abs(b[-1,0]-10.368)<=1./hz
        x=z['inlet'];act=x[x[:,3]>0]
        assert len(act)==q['inlet_loaded_steps']and np.max(abs(b[:,5]+b[:,46:49].sum(1)-b[:,53]-b[:,54]))<1e-5
        assert not len(act)or max(act[:,5])<5.88
        origin=read(base/f'退出/{nm}_末段表面.json')
        assert origin['extension_sha']==sha(f)and origin['base_sha']==q['main']
        tails.append(dict(case=k,hz=hz,initial_metal_gap_mm=origin['initial']['core_gap_mm'],initial_nut_gap_mm=origin['initial']['nut_gap_mm'],
           first_full_bound_ms=q['first_clear_ms'],after_centre_end_D_mm=q['end_D_mm'],maximum_tilt_deg=q['max_tilt_deg'],max_transverse_mm=q['max_radial_offset_mm'],
           final_disjoint=q['final_clear'],disjoint_steps_radial=q['certified_offside_steps'],max_guide_plus_inlet_N=q['peak_guide_N'],last_guide_plus_inlet_N=b[-1,19],
           inlet_onset_ms=q['inlet_first_after_ms'],inlet_peak_N=q['inlet_force_peak_N'],inlet_pressure_steps=q['inlet_loaded_steps'],min_inlet_gap_mm=-q['deepest_inlet_mm'],
           positive_rigid_contacts_socket_core=origin['core_hits'],positive_rigid_contacts_socket_nut=origin['nut_hits'],frames_sampled=origin['n']))
 # Supplemental branches are still within the centered registration envelope.
 for group in ['三维换向','限扭','长保持']:
    for p in sorted((base/group).glob('*.npz')):
        with np.load(p,allow_pickle=False)as z:
            for name in ('trace','approach','reverse'):
                if name not in z:continue
                a=z[name];dist,off=projections(a)
                assert min(dist)>0. and max(off)<1.
                tests.append(dict(case=p.stem+' '+name,hz=7680,steps=len(a),max_off_axis_mm=max(off),necessary_broadphase_samples=0,replay_steps=0,positive_added_contacts=0,unchanged=True))
 dest.mkdir(parents=True,exist_ok=True)
 write(dest/'修正范围.csv',tests);write(dest/'几何分离.csv',tails)
 print('Objects and primary projection tests:',len(tests),'full-command extensions:',len(tails))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('assertions required')
 p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,default=V);check_all(p.parse_args().dest)
