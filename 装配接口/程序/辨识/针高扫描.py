"""J599 C only. Sensitivity of the axial entry transient to relative contact
arrival height using the registered one-pair loading table. Constant offsets
within a trajectory. No prescribed load or geometry change in the L plant.
The large offsets are counterfactual, not a manufacturing distribution."""
import os,sys,tempfile,subprocess as sp,json,time,csv,shutil,hashlib
from pathlib import Path
import numpy as np
from 整程 import sha,base
def run():
    src=base.parent/'J599-S3/模型';profile=src/'力学/pin.csv';layout=src/'contacts.csv'
    pos=np.loadtxt(layout,skiprows=1,delimiter=',',usecols=(3,4));assert pos.shape==(128,2)
    values=np.loadtxt(profile,skiprows=1,delimiter=',')
    x=values[:,0];law=values[:,2]+values[:,5];step=.0005
    assert np.max(abs(np.diff(x)-step))<1.e-12 and law[0]==0. and np.ptp(law[-10:])<1.e-12
    samples=3801;start=11.0;axis=start+step*np.arange(samples)
    seed=20261230;generator=np.random.default_rng(seed)
    # Match the mean height of each arm, independently of spread. A paired
    # spatial ordering test keeps the set of heights exactly the same.
    spans=[.02,.05,.2,.5,1.];mc=512
    row=[np.zeros(len(pos))];info=[('baseline',0.,0)]
    rand=generator.uniform(-.5,.5,(mc,128))
    rand-=rand.mean(axis=1,keepdims=True)
    # Keep the .02 mm case strictly within 0..0.02 mm retraction.
    rand/=np.maximum(1.,2.*abs(rand).max(axis=1,keepdims=True))
    for span in spans:
        center=.01 if span==.02 else 0.
        row.append(np.full(128,center));info.append(('shared_mean',span,0))
        for i in range(mc):
            row.append(rand[i]*span+center);info.append(('independent',span,i))
        # Opposite spatial assignments of the same values.
        for name,sort in [('increasing_x',np.argsort(pos[:,0],kind='stable')),('decreasing_x',np.argsort(-pos[:,0],kind='stable'))]:
            v=np.zeros(128);v[sort]=np.sort(rand[0])*span+center;row.append(v);info.append((name,span,0))
    offsets=np.ascontiguousarray(row,dtype='<f8');assert np.max(np.ptp(offsets,axis=1))<=1.+1.e-10
    src_gpu=Path(__file__).with_suffix('.cu')
    compiler=shutil.which('nvcc');assert compiler
    with tempfile.TemporaryDirectory()as t:
        u=Path(t);app=u/'phase';inp=u/'in';out=u/'out'
        with inp.open('wb')as f:
            f.write(np.array([len(row),len(x),samples],'<i4').tobytes());f.write(np.array([start,step],'<f8').tobytes())
            for v in ([x[0]],law,pos,offsets):f.write(np.ascontiguousarray(v,dtype='<f8').tobytes())
        tic=time.perf_counter()
        sp.run([compiler,'-O3','--fmad=false','-arch=sm_86','-std=c++17',src_gpu,'-o',app],check=True)
        elapsed=time.perf_counter()-tic;tic=time.perf_counter()
        raw=sp.check_output([app,inp,out],text=True).strip().splitlines()
        compute=time.perf_counter()-tic
        v=np.fromfile(out,dtype='<f8').reshape(-1,4)
        assert v.shape==(len(row),4)and np.isfinite(v).all()
        print(raw,'compile',elapsed,'incl init',compute,flush=True)
    # Reference uses np.interp on the original CSV, never CUDA index math.
    tests=[j for j,(kind,span,i)in enumerate(info)if kind!='independent'or i in (0,112,217,379,511)]
    mismatch=[];positions=[]
    for j in tests:
        q=np.interp(axis[:,None]-offsets[j],x,law,left=0.,right=law[-1])
        F=q.sum(1);arm=np.hypot(*(q@pos).T)
        force0=np.interp(v[j,1]-offsets[j],x,law,left=0.,right=law[-1])
        moment0=np.interp(v[j,3]-offsets[j],x,law,left=0.,right=law[-1])
        positions.append([abs(force0.sum()-F.max()),abs(np.linalg.norm(moment0@pos)-arm.max())])
        mismatch.append([abs(v[j,0]-F.max()),abs(v[j,2]-arm.max())])
    error=np.max(mismatch,axis=0);assert np.max(error)<1.e-7,error
    locerr=np.max(positions,axis=0);assert np.max(locerr)<1.e-7,locerr
    assert abs(v[0,0]-128.*law.max())<1.e-7
    def summary(span):
        ids=np.array([j for j,(n,b,i)in enumerate(info)if n=='independent'and b==span])
        assert len(ids)==mc
        ref=info.index(('shared_mean',span,0));sorted_x=info.index(('increasing_x',span,0));sorted_r=info.index(('decreasing_x',span,0))
        assert np.allclose(v[sorted_x,0],v[sorted_r,0],rtol=0.,atol=1.e-9)
        assert np.allclose(offsets[ids].mean(axis=1),offsets[ref].mean(),atol=1.e-10)
        return dict(span_limit_mm=span,actual_max_span_mm=float(np.ptp(offsets[ids],axis=1).max()),
            control_N=v[ref,0],entry_peak_q05_q50_q95_N=np.quantile(v[ids,0],[.05,.5,.95]).tolist(),
            moment_q05_q50_q95_Nmm=np.quantile(v[ids,2],[.05,.5,.95]).tolist(),
            arrangement_triplet_N=v[[ids[0],sorted_x,sorted_r],0].tolist(),
            arrangement_triplet_Nmm=v[[ids[0],sorted_x,sorted_r],2].tolist())
    rows=[summary(width)for width in spans]
    rec=dict(source=sha(profile),layout=sha(layout),program=sha(Path(__file__)),cuda=sha(src_gpu),device=raw[0],payload_bytes=int(raw[1]),
         sensor_data=False,skipped_physics_steps=0,seed=seed,replicates_per_span=mc,shapes=len(v),depths=samples,
         grid_mm=[start,axis[-1],step],terminal_lookups=len(v)*samples*128,
         table='elastic_N plus drag_in_N; off-axis, bore, seal and thread omitted',
         mode='Static relative arrival scatter. All distributions are sensitivity scenarios only.',
         cpu_checked=len(tests),grid_peaks_only=True,reused_demeaned_layouts=mc,aligned_bending_Nmm=v[0,2],
         max_error_at_returned_peak_N=locerr[0],max_error_at_returned_bend_Nmm=locerr[1],cpu_max_error_N=error[0],cpu_max_error_Nmm=error[1],aligned_N=v[0,0],
         sliding_N=law[-1]*128,results=rows)
    folder=base/'验证/L定版/针高敏感性';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'分布.csv').open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['ordering','design_span_mm','sample','actual_span_mm','axial_peak_N','depth_mm','bending_peak_Nmm','depth_at_bending_mm'])
        for j,(a,b,c)in enumerate(info):writer.writerow([a,b,c,float(np.ptp(offsets[j])),*v[j]])
    rec['csv']=sha(folder/'分布.csv')
    (folder/'汇总.json').write_text(json.dumps(rec,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    for item in rows:print(item['span_limit_mm'],np.round(item['entry_peak_q05_q50_q95_N'],4),np.round(item['arrangement_triplet_Nmm'],3))
    print('errors',error,'checked',len(tests),'tick-index pairs',rec['terminal_lookups'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('enable checks')
    run()
