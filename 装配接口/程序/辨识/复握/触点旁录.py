"""Identify which contact pair carries a high-rate force impulse. Replay
exactly one stored command window. Report only after matching the entire
force, motion and joint streams before and after adding the observer.
"""
from pathlib import Path
import sys,os,inspect,shutil,json,csv,subprocess as sp
import numpy as np
from 瞬态复验 import here,original,flags,once,base,read,sha
def build(model,path):
    s=inspect.getsource(original.compile_window)
    key="        log=(base/'程序/辨识/力峰接触.hpp').read_text()"
    s=once(s,key,"        log=observer.read_text()")
    s=once(s,'str(f),str(sdk/','str(f),*flags(src),str(sdk/')
    scope=dict(vars(original),observer=here/'峰值旁录.hpp',flags=flags)
    exec(compile(s,'<contact-replay>','exec'),scope)
    return scope['compile_window'](model,path,observe=True)
def inspect_window(e,ev,tag,scale):
    doc,=list((ev/'瞬态').glob(tag+'_peak_*.json'));x=read(doc)
    trial=e/'整程'/tag;model=e/tag.split('_')[0]/'模型'
    source=e/'多窗'/tag/str(x['stage']) if x.get('shared_targets')else e/'瞬态'/tag
    src=source/('peak_'+str(x['step_zero']))
    obs=e/'细节'/tag;obs.mkdir(exist_ok=True,parents=True)
    cfg=next(i for i in x['rows']if i['factor']==scale)
    root=obs/str(scale);root.mkdir(exist_ok=True)
    for k,n in [('event','snapshot'),('actions','commands')]:
        if not (root/k).exists():shutil.copyfile(src/k,root/k)
        assert sha(root/k)==x[n]
    assert sha(src/str(scale)/'2.f64')==cfg['sha']
    lib=obs/'probe.so'
    if not lib.exists():lib=build(model,obs)
    start=x['start_step']-x['capture_step'];end=x['stop_step_exclusive']-x['capture_step']
    run=root/'result'
    if not(run/'run.json').is_file():
        run.mkdir();env=dict(os.environ,SAMPLE_STEPS=str(end),SAMPLE_FIRST=str(start),SAMPLE_END=str(end),SAMPLE_SCALE=str(scale),
                J35_REPLAY_END=str(x['stage']),SAMPLE_DIR=str(root),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_WINDOW_THREAD','J35_BEARING_LOG','F_ORBIT_LEDGER','J35_SINGLE_TEST'):env.pop(k,None)
        sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,trial,run,str(x['stage']),'4',lib],env=env,check=True,cwd=model)
    status=read(run/'run.json');assert status['code']==0 and not status['warnings']
    shared={}
    for k in ['2.f64','digits.f32','digits.f32.contact','digits.f32.hand','digits.f32.split','pressure.f64','loom.f64']:
        assert sha(run/k)==sha(src/str(scale)/k),k
        shared[k]=sha(run/k)
    import pandas as pd
    details=pd.read_csv(root/'detail.csv')
    x0=np.fromfile(run/'2.f64',dtype='<f8').reshape(-1,22)
    assert len(x0)==(end-start)*scale
    chosen=[];vals=[]
    for idx in range(3):
        y=x0[:,[19,13,7][idx]];k=int(np.argmax(y))
        z=details[details.digit==idx+1].copy()
        assert max(abs(z.time_s-x0[z.row,0]))<1.e-9
        total=z.groupby('row').normal_N.sum().reindex(np.arange(len(x0)),fill_value=0.).values
        assert np.max(abs(total-x0[:,[17,11,5][idx]]))<1.e-7
        steps=round(.00025*scale*7680)
        q=z[(z.row>=k-steps)&(z.row<=k+steps)&(z.normal_N>0.)].copy()
        q.insert(0,'relative_us',(q.row-k)*(1.e6/(scale*7680)))
        chosen.append(q)
        peak=q[q.row==k];assert len(peak)
        data=dict(kit=idx+1,row=k,peak_N=float(y[k]),peak=peak.to_dict(orient='records'),
           contact_labels=sorted(set(zip(q.hand,q.ring))),min_normal_N=float(total[max(k-steps,0):k+steps+1].min()),
           max_normal_N=float(total[max(k-steps,0):k+steps+1].max()),actuator_range_Nm=[float(q.driven_motor_Nm.min()),float(q.driven_motor_Nm.max())],
           max_solver_iterations=int(q.iters.max()),peak_single_N=float(peak.normal_N.max()),
           friction_work_J=float(q.friction_power_W.sum()/(scale*7680)))
        vals.append(data)
        print(tag,scale,idx+1,k,data['contact_labels'],round(y[k],3),data['max_solver_iterations'],flush=True)
    dst=ev/'峰点旁录';dst.mkdir(parents=True,exist_ok=True);out=dst/(tag+'_'+str(scale)+'.csv')
    pd.concat(chosen).to_csv(out,index=False,lineterminator='\n',float_format='%.14g')
    summary=dict(case=tag,source=sha(doc),rate_Hz=7680*scale,factor=scale,rows=len(x0),compared=shared,peak_details=vals,driver=sha(Path(__file__)),
        observer=sha(here/'峰值旁录.hpp'),article=sha(obs/'probe.cpp'),binary=sha(lib),all_pairs=sha(root/'detail.csv'),samples=sha(out))
    out.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    assert __debug__
    for level in (1,64):inspect_window(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3],level)
