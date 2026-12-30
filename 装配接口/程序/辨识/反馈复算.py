"""Compile the registered L estimator without MuJoCo, then replay all decisions
from its 43 independent input fields. Reconstruct the digital bridge clock.
No reference or run file is changed or re-scored.
"""
from pathlib import Path
import json,hashlib,sys,subprocess as sp,os,argparse,math,tempfile,shutil
import numpy as np,pandas as pd
from 整程 import sha,read

def run(L,b,d,out,cache):
    late=d/'finish';model=read(b/'model_provenance.json')
    if not(late/'trajectory.csv.guard').exists()or not (late/'trajectory.csv.guard').stat().st_size:return
    assert model['source_nq']==30
    src=L/'辨识/控制器';log=read(d/'manifest.json')
    p=cache/d.name
    assert sha(b/'control/load_guard.hpp')==sha(src/'control/load_guard.hpp')
    assert sha(b/'control/wrench.hpp')==sha(src/'control/wrench.hpp')
    assert sha(b/'finish/continuous.cpp')==sha(src/'finish/continuous.cpp')
    dest=out/'反馈';dest.mkdir(exist_ok=True,parents=True);p.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory()as w:
        tree=Path(w)
        (tree/'工具').mkdir();(tree/'tmp').mkdir()
        for f in ('信号重放.py','数字分配.cpp','保护复算.py'):
            shutil.copyfile(L/'工具'/f,tree/'工具'/f)
        sys.path.insert(0,str(tree/'工具'))
        import 信号重放 as audit
        assert Path(audit.__file__).resolve()==tree/'工具/信号重放.py'
        def array(f,n):
            item='finish/trajectory.csv.'+f
            assert log[item]==sha(d/item)
            return audit.prefix(late,f,n)
        x=array('guard',78);tick=array('ticks',29);s=array('sensing',14)
        a=array('allocation',24);y=array('bridge',5)
        n=(late/'m2_steps.f64').stat().st_size//(8*18)
        assert len(s)==len(a)==len(tick)==len(x)==n//32 and len(y)==n*1000//7680
        fid=np.arange(1,len(y)+1,dtype=np.int64);used=s[:,0].astype(np.int64)*1000//7680
        assert np.array_equal(s[:,:2],a[:,:2])
        assert np.array_equal(y[:,0],fid) and np.array_equal(y[:,1],(fid*7680+999)//1000)
        assert np.array_equal(used,a[:,3]) and np.array_equal(y[used-1,2:5],a[:,4:7])
        cal=read(b/'data/transducers.json')
        slope=np.array([v['ADC拟合Nm每格']for v in cal]);intercept=np.array([v['ADC拟合截距Nm']for v in cal])
        raw=np.rint((y[:,2:5]-intercept)/slope).astype('<i2')
        assert np.all(y[0,2:5]==0.);raw[0,:]=-1
        assert np.all((raw[1:]>=0)&(raw[1:]<4096))
        restored=raw*slope+intercept;restored[0]=0.
        assert np.array_equal(y[:,2:5],restored)
        np.savez_compressed(p/'控制报文.npz',meas=np.ascontiguousarray(s.T),flexion=np.ascontiguousarray(a.T),codes=raw.T)
        np.savez_compressed(p/'滤后腕力.npz',wrist=np.ascontiguousarray(tick[:,14:20].T))
        z=audit.validate(d,p,src/'control')
        h=read(d/'result.json')
        contacts=np.memmap(d/'digits.f32',dtype='<f4',mode='r').reshape(-1,24)[-n:]
        rec=[];codes=raw[used-1]
        for i in np.nonzero(x[:,71]>0.)[0]:
            j=int(x[i,0]);where=contacts[max(j-32,0):j]
            f=np.linalg.norm(where[:,15:].reshape(-1,3,3),axis=2)
            assert len(f)==32
            u=int(x[i,71])
            causes=['none','digital_input_invalid','sustained_risk','imbalance_or_loss','single_finger','instant_risk','eccentricity']
            assert 1<=u<=6
            if u==1:assert x[i,9]!=0.
            if u==2:assert i>=3 and np.all(x[i-3:i+1,58:61].max(1)>30.)
            if u==5:assert x[i,58:61].max()>34.
            history=[]
            for k in range(max(0,i-3),i+1):
                stop=int(x[k,0]);slab=contacts[stop-32:stop,15:].reshape(-1,3,3)
                real=np.linalg.norm(slab.astype('f8'),axis=-1)[:,::-1]
                assert len(real)==32
                history.append(dict(step=stop,risk_N=x[k,58:61][::-1].tolist(),
                    estimated_N=x[k,52:55][::-1].tolist(),resultant_mean_N=real.mean(0).tolist(),resultant_max_N=real.max(0).tolist()))

            rec.append(dict(step=j,control_tick=int(i+1),action=int(x[i,1]),t=float(tick[i,1]),
                         flag=u,reason=causes[u],last_packets=history,risk_N=x[i,58:61][::-1].tolist(),ADC_kit=codes[i,::-1].tolist(),instrument_invalid=bool(x[i,9]),
                         digital_fullscale_kit=(codes[i,::-1]==4095).tolist(),estimated_N=x[i,52:55][::-1].tolist(),
                         observed_peak_N=f.max(0)[::-1].tolist(),observed_mean_N=f.mean(0)[::-1].tolist(),
                         finger_target_change_rad=(x[i,64:67]-x[i,19:22])[::-1].tolist()))
        assert len(rec)==z['报警数']
        final=dict(name=d.name,result=sha(d/'result.json'),grade=h['outcome'],run=sha(d/'input.json'),raw=sha(late/'trajectory.csv.guard'),
            model=sha(b/'model_provenance.json'),program=sha(Path(__file__)),original_reader=sha(L/'工具/信号重放.py'),
            decision=z,valid_bridge_packets=len(y)-1,raw_min_count=(raw[1:]==0).sum(0)[::-1].tolist(),
            raw_max_count=(raw[1:]==4095).sum(0)[::-1].tolist(),events=rec)
        (dest/(d.name+'.json')).write_text(json.dumps(final,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
        print(d.name,z['采样拍数'],z['独立重放最大差'],[(r['flag'],r['ADC_kit'])for r in rec])
if __name__=='__main__':
    if not __debug__:raise SystemExit('Original checks must be enabled')
    x=argparse.ArgumentParser(description=__doc__)
    for n in ('project','model','trial','evidence','cache'):x.add_argument(n,type=Path)
    a=x.parse_args();run(a.project.resolve(),a.model.resolve(),a.trial.resolve(),a.evidence.resolve(),a.cache.resolve())
