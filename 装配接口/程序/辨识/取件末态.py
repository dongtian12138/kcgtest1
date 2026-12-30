"""Capture the missing last cable and arm frame after an early pickup stop.
Only a private repeat exports the terminal state, after the motion. Require
exact original motion and force traces before accepting the additional frame.
"""
from pathlib import Path
import argparse,os,sys,json,shutil,subprocess as sp
import numpy as np
from 整程 import sha,read
def run(L,m,r,out,raw,recover):
    meter=r.with_name(r.name+'-meter');stamp=read(meter/'registration.json')
    assert sha(m/'model_provenance.json')==stamp['model']
    assert read(r/'result.json')['outcome']=='STOP_PICKUP'
    w=raw/r.name;p=w/'source';t=w/'copy';dest=w/'tail.npz'
    file='twin/simulate.py';code=(m/file).read_text()
    head='def write_inputs(t, folder):'
    assert code.count(head)==1
    code=code.replace(head,head+"""
    import os
    np.savez(os.environ['J35_LAST_STATE'],time=t.d.time,pose=t.d.qpos,wire=t.wire)""")
    if not recover:
        if shutil.disk_usage(raw.parent).free<307*2**30:raise OSError('300 GiB reserve')
        w.mkdir(parents=True);shutil.copytree(m,p,ignore=shutil.ignore_patterns('bin','__pycache__','*.so','*.pyc'))
        (p/'bin').mkdir()
        for f in (m/'bin').glob('hand-*.bvh'):shutil.copyfile(f,p/'bin'/f.name)
        (p/file).write_text(code)
        env=dict(os.environ,J35_LAST_STATE=str(dest),J35_LOG=str(w),J35_BEARING_LOG=str(w/'bearing.f64'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        for k in ('PYTHONPATH','PYTHONHOME','KCG_ORIGINAL','PYTHONOPTIMIZE'):env.pop(k,None)
        argv=[sys.executable,'-Bu',L/'工具/单次.py',stamp['case'],'--condition',stamp['quality'],'--src',p,'--out',t,'--pickup-only']
        if stamp['lab']=='轨道':argv.append('--orbit')
        with (w/'run.log').open('w')as fp:sp.run(argv,cwd=L,env=env,check=True,stdout=fp,stderr=sp.STDOUT)
    a=read(r/'input.json');b=read(t/'input.json');assert (p/file).read_text()==code
    assert a['source'][file]==sha(m/file)and b['source'][file]==sha(p/file)
    for k,h in a['source'].items():
        if k!=file:assert b['source'][k]==h,k
    for k in ('scene','settings','sub','policy'):assert a[k]==b[k],k
    assert read(t/'result.json')==read(r/'result.json')
    import csv
    def history(x):
        with (x/'pickup/history.csv').open()as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            assert float(row.pop('wall'))>=0.
        return rows
    assert history(t)==history(r)and len(history(r))>0
    files={}
    for k in ['harness.f64','digits.f32','digits.f32.hand','digits.f32.contact','cable_hand.f64','pickup/coordinates.npz',
              'pickup/depth.npz','pickup/parameters.json','0.f64','bearing.f64']:
        x,y=(meter/k,w/k)if k in ('0.f64','bearing.f64')else(r/k,t/k)
        assert sha(x)==sha(y),k
        files[k]=sha(x)
    with np.load(dest,allow_pickle=False)as z:
        state=z['wire'];time=float(z['time']);pose=z['pose']
    assert state.shape==(1280,)and pose.shape==(30,)
    end=np.memmap(meter/'0.f64','<f8','r').reshape(-1,22)
    assert np.array_equal(pose[-2:],end[-1,2:4])and time==end[-1,0]
    clock=np.memmap(r/'harness.f64','<f8','r').reshape(-1,240)
    assert state[79]>=clock[-1,23] and state[80]>=clock[-1,24]
    report=dict(name=r.name,program=sha(Path(__file__)),source=stamp['model'],input=sha(r/'input.json'),
        observer=sha(p/file),identical=files,final=sha(dest),steps=len(end),last_sample_s=clock[-1,0],
        history_rows_except_wall=len(history(r)),end_s=time,residual_mm=1000.*state[85],rescored=False)
    folder=out/'取件末态';folder.mkdir(exist_ok=True,parents=True)
    (folder/(r.name+'.json')).write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print(r.name,len(end),'terminal state checked',time,state[79:81],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    a=argparse.ArgumentParser()
    for n in ['l','model','trial','out','raw']:a.add_argument(n,type=Path)
    a.add_argument('--recover',action='store_true')
    v=a.parse_args();run(v.l.resolve(),v.model.resolve(),v.trial.resolve(),v.out.resolve(),v.raw.resolve(),v.recover)
