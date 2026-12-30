"""Check calibrated camera offsets using geometry-only ideal and noisy
back-face samples, then verify the cable mount from the entire run.
The estimator sees only the measured point clouds, never an angle label.
"""
from pathlib import Path
import argparse,os,json,sys,hashlib,csv
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation
from 校准 import points,read,sha,Model,meshes,base
dest=base/'验证/平衡/传动与线束/线束起点'
def cloud_test(original,actual,out):
    import importlib
    for folder in (original,actual):
        # Each load imports the twin belonging to that model.
        for key in list(sys.modules):
            if key=='twin'or key.startswith('twin.'):del sys.modules[key]
        sys.path.insert(0,str(folder))
        fn=importlib.import_module('twin.inhand')
        assert Path(fn.__file__).resolve()==(folder/'twin/inhand.py').resolve()
        if folder==original:old=fn.face
        else:new=fn.face
        sys.path.pop(0)
    before=read(original/'model_provenance.json');doc=read(actual/'model_provenance.json')
    assert doc['mount_geometry']['source']==sha(original/'model_provenance.json')
    assert before['target']==doc['target']
    length,face,area,_=points(doc);z=Model.from_build(doc)
    a,b=next((x,t)for k,x,t in meshes(z.glb)if k=='P26_grommet')
    tri=a[b];radius=np.linalg.norm(tri.mean(1)[:,:2],axis=1)
    ok=(radius>=9.4)&(radius<14.65)&(np.abs(tri[:,:,2]-face).max(1)<1.e-4)
    tri=tri[ok]
    weight=np.abs(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]);weight/=weight.sum()
    rng=np.random.default_rng(599)
    s=tri[rng.choice(len(tri),1280,p=weight)]
    v=np.einsum('ij,ijk->ik',rng.dirichlet(np.ones(3),len(s)),s)
    assert abs(v[:,2]-face).max()<1.e-4
    # Ideal concentric sleeve-band samples just regularize the lateral fit.
    # No information about polarization or about the direction of any key.
    az=np.linspace(0,2*np.pi,480,endpoint=False)
    u=np.c_[18.25*np.cos(az),18.25*np.sin(az),np.full_like(az,24.8)]
    values=[];tag=doc['target']
    for noise in [0.,.05]:
        for i in range(32):
            rotation=Rotation.from_euler('xyz',rng.uniform([-.9,-.9,-180],[.9,.9,180]),degrees=True).as_matrix()
            pos=rng.uniform(-.4,.4,3)
            y=np.vstack([v,u])@rotation.T+pos
            y+=rng.normal(scale=noise,size=y.shape)
            left,right=old(y),new(y)
            assert left and right
            n=rotation[:,2]
            def axial(s):return float((s['point']-pos)@n)
            p,q=axial(left),axial(right)
            assert np.array_equal(left['normal'],right['normal'])
            assert abs(q-p-(31.0134-face)*(np.array(left['normal'])@n))<1.e-8
            values.append(dict(model=tag,sample=i,noise_std_mm=noise,old_error_mm=p,new_error_mm=q,
              unchanged_normal=True,angular_error_deg=float(np.degrees(np.arccos(np.clip(left['normal']@n,-1.,1.))))))
    out.mkdir(exist_ok=True,parents=True)
    with (out/(tag+'_相机基准.csv')).open('w',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(values[0]),lineterminator='\n');w.writeheader();w.writerows(values)
    state=dict(**doc['mount_geometry'],model_digest=sha(actual/'model_provenance.json'),camera=sha(actual/'twin/inhand.py'),
          beam=sha(actual/'physics/rod.hpp'),load=sha(actual/'physics/contact.hpp'),variants=[])
    for noise in (0.,.05):
        pick=[x for x in values if x['noise_std_mm']==noise]
        r=dict(sigma_mm=noise,n=len(pick),median_before_mm=float(np.median([x['old_error_mm']for x in pick])),
            median_after_mm=float(np.median([x['new_error_mm']for x in pick])),max_abs_new_mm=max(abs(x['new_error_mm'])for x in pick))
        state['variants'].append(r)
        print(tag,r)
    (out/(tag+'_校准.json')).write_text(json.dumps(state,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def replay(folder,trial,out):
    meta=read(folder/'model_provenance.json')
    T=meta.get('mount_geometry',{})
    z=Model.from_build(meta);expected=T.get('lever_mm',z.S['plug_length'])
    log=trial/'harness.f64';trace=np.memmap(log,'<f8','r').reshape(-1,240);ts=trace[:,0]
    assert np.all(np.isfinite(trace))and np.all(np.diff(ts)>0)
    with np.load(trial/'pickup/coordinates.npz')as tube:
        a=np.vstack([tube['stage_'+str(j)][:,:31]for j in range(len(tube.files))])
    n=len(a);entry=np.load(trial/'start/poses.npy',mmap_mode='r')
    model=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'))
    assert model.nq==30
    start=n+len(entry);hz=read(trial/'input.json')['sub']*1920
    idx=np.where(ts<start/1920.-1.e-7,np.rint(ts*1920),start+np.rint((ts-start/1920)*hz)).astype(int)
    v=np.full((len(idx),31),np.nan)
    v[idx<n]=a[idx[idx<n]]
    g=(idx>=n)&(idx<start);v[g]=entry[idx[g]-n]
    if max(idx)>=start:
        with np.load(trial/'start/carry.npz')as carry:v[idx==start]=carry['live'][:31]
        end=np.memmap(trial/'finish/trajectory.csv.poses','<f8','r').reshape(-1,31)
        v[idx>start]=end[idx[idx>start]-start-1]
    assert np.isfinite(v).all()and np.max(abs(v[:,0]-ts))<2.e-6
    first=int(model.joint('payload').qposadr[0])+1
    axis=Rotation.from_quat(v[:,first+3:first+7][:,[1,2,3,0]]).as_matrix()[:,:,2]
    p=trace[:,228:231]-v[:,first:first+3]
    length=np.einsum('ij,ij->i',p,axis)
    err=np.linalg.norm(p-expected*axis,axis=1)
    correct=bool(T)
    assert np.max(abs(length-(expected if correct else 31.0134)))<1.e-6
    if correct:assert max(err)<1.e-6
    result=dict(trial=trial.name,version=sha(folder/'model_provenance.json'),corrected=correct,
        model_length_mm=expected,n=len(idx),sampled_length_mm=[float(length.min()),float(length.max())],
        peak_offset_mm=float(err.max()),source=sha(log),grade=read(trial/'result.json')['outcome'],status=sha(trial/'result.json'),
        peak_wire_load_N=float(np.linalg.norm(trace[:,10:13],axis=1).max()),peak_wire_moment_Nm=float(np.linalg.norm(trace[:,13:16],axis=1).max()))
    out.mkdir(exist_ok=True,parents=True)
    (out/(trial.name+'_取点.json')).write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(trial.name,len(ts),max(err))
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires Python without -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--camera',nargs=2,type=Path);p.add_argument('--run',nargs=2,type=Path)
    p.add_argument('--out',type=Path,default=dest);x=p.parse_args()
    if x.camera:cloud_test(*x.camera,x.out)
    if x.run:replay(*x.run,x.out)
