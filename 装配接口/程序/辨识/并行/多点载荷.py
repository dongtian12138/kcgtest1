"""Distinguish a large scalar sum of compressive loads from fingertip
resultant and net twisting moment. Same state, frozen motor commands.
Refine around one point of interest without rerunning an assembly."""
import numpy as np,sys,csv,json,os,subprocess as sp,inspect,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[1])]
import 短窗复核 as original
from 整程 import sha,read,base
from 几何 import prepare,flags,once
def build(m,tmp):
    prepare(m,tmp)
    fn=inspect.getsource(original.compile_window)
    fn=once(fn,"        step='p.step(v[0]);'",'''        log=log.replace("if(value<=high[j] || value<=0.)continue;","if(j!=2 || value<=0.)continue;")
        step='p.step(v[0]);' ''').replace("step='p.step(v[0]);' \n","step='p.step(v[0]);'\n")
    fn=once(fn,"str(f),str(sdk/","str(f),*flags(path),str(sdk/")
    env=dict(vars(original),flags=flags)
    exec(compile(fn,'<point-observer>','exec'),env)
    return env['compile_window'](m,tmp,observe=True)
def go(model,w,dest):
    meta=read(w/'input.json');r=w/meta['trial']
    assert sha(r/'start/live.mjb')==read(r/'manifest.json')['start/live.mjb']
    assert meta['short']==sha(w/'short.f64')
    raw=np.memmap(w/'short.f64','<f8','r').reshape(-1,22)
    i=meta['raw_peak_normal']-meta['start'];a=i-64;b=i+65
    assert i==raw[:,16].argmax() and 0<a<b<len(raw)
    tmp=w/'replay';lib=tmp/'probe.so'
    if not lib.exists():lib=build(model,tmp)
    output=[]
    for scale in [0,1,2,4,8,16]:
        q=tmp/str(scale)
        if not(q/'run.json').exists():
            q.mkdir()
            env=dict(os.environ,SAMPLE_STEPS=str(b),SAMPLE_FIRST=str(a),SAMPLE_END=str(b),SAMPLE_SCALE=str(scale),
                SAMPLE_DIR=str(tmp),J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(q/'bearing.f64'),
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            for k in ('PYTHONPATH','PYTHONHOME','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT'):env.pop(k,None)
            sp.run([sys.executable,'-Bu',here.parent/'换握实验.py','child',model,r,q,str(meta['stage']),lib],env=env,cwd=model,check=True)
            if scale:shutil.copyfile(tmp/'contacts.csv',q/'contacts.csv')
        status=read(q/'run.json')
        assert status['code']==0 and not status['warnings']
        rec=np.fromfile(q/'2.f64','<f8').reshape(-1,22)
        if not scale:
            assert rec.tobytes()==raw[:b].tobytes()
            print('prefix',len(rec),'byte identical',flush=True);continue
        if scale==1:assert rec.tobytes()==raw[a:b].tobytes()
        assert len(rec)==scale*(b-a)
        j=int(np.argmax(rec[:,16]));q0=rec[j]
        with (q/'contacts.csv').open()as fp:
            selected=[v for v in csv.DictReader(fp)if int(v['tick'])==a+j//scale and int(v['sub'])==j%scale]
        assert selected and all(int(x['finger'])==1 for x in selected)
        point=np.array([[float(x[k])for k in ['fx_N','fy_N','fz_N','normal_N','axis_torque_Nmm','nx','ny','nz']] for x in selected])
        assert abs(np.linalg.norm(point[:,:3].sum(axis=0))-q0[19])<1.e-8
        assert abs(point[:,3].sum()-q0[16])<1.e-8 and abs(point[:,4].sum()-q0[20])<1.e-8
        norms=point[:,5:8];c=norms@norms.T
        vals={k:float(q0[i])for i,k in [(16,'sum_normal_N'),(18,'peak_point_N'),(19,'net_N'),(20,'moment_Nmm')]}
        vals.update(hz=scale*7680,contacts=len(selected),offset=j,force_peak_N=float(max(rec[:,19])),sum_impulse_Ns=float(np.sum(rec[:,16])/(7680*scale)),
               max_normal_separation_deg=float(np.rad2deg(np.arccos(np.clip(np.min(c),-1.,1.)))),positions=[{k:v for k,v in x.items()if not k.startswith('q')}for x in selected],signature=sha(q/'2.f64'))
        print(scale,len(selected),round(vals['sum_normal_N'],5),round(vals['net_N'],4),round(vals['max_normal_separation_deg'],4),flush=True)
        output.append(vals)
    result=dict(source=meta,window=[a,b],input=sha(r/'manifest.json'),model=sha(model/'model_provenance.json'),program=sha(Path(__file__)),sample=sha(tmp/'actions'),observer=sha(tmp/'probe.cpp'),results=output)
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(meta['trial']+'.json')).write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__;go(*[Path(p).resolve()for p in sys.argv[1:4]])
