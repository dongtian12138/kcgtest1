"""Closed-loop mechanical sensitivity only. Branch before any nonzero face
load and use the same command table, L controller, noise and harness. Compare
a fixed set of actions. This tool never sets a success/failure grade."""
from pathlib import Path
import argparse,csv,json,os,sys,hashlib,shutil,tempfile,subprocess as sp,time
import numpy as np,mujoco as mj
from 整程 import base,sha,read
sys.path.insert(0,str(Path(__file__).parent/'检索'))
from 原步核对 import instrument,changed,equal
def compile_variant(model,key,folder,end,prune):
    dst=folder/'src';dst.mkdir()
    for sub in ('physics','finish'):
        shutil.copytree(model/sub,dst/sub,ignore=shutil.ignore_patterns('bin','__pycache__','*.so'))
    src=dst/'finish/continuous.cpp';plant=src.parent/'plant.hpp'
    if prune:plant.write_text(instrument(plant.read_text()))
    # Stop *before* a fixed action, without shortening the look-ahead table.
    entry='    for(int j=at;j<count;j++){'
    a=changed(src.read_text(),entry,entry+f'\n        if(j=={end})return;')
    src.write_text(a)
    f=dst/'physics/mate_tables.hpp'
    vals=read(base/'参量'/(key+'对照.json'))if key!='标称'else dict(G_lip=1.,G_ring=1.)
    assert set(vals)=={'G_lip','G_ring'}
    s=f.read_text()
    for k,h in vals.items():
        name=k.lower()
        s=changed(s,'inline constexpr double '+name+' = 1;',f'inline constexpr double {name} = {h:.15g};')
    f.write_text(s)
    delta=[str(q.relative_to(dst))for q in dst.rglob('*')if q.is_file()and sha(q)!=sha(model/q.relative_to(dst))]
    assert sorted(delta)==sorted(['finish/continuous.cpp']+(['finish/plant.hpp']if prune else[])+(['physics/mate_tables.hpp']if key!='标称'else[]))
    lib=folder/'sensitivity.so';sdk=Path(mj.__file__).resolve().parent
    sp.run(['g++','-std=c++17','-march=native','-O3','-fPIC','-shared','-ffp-contract=off',
            '-I'+str(sdk/'include'),'-I'+str(Path(__file__).resolve().parent/'检索'),
            '-I'+str(dst/'finish'),'-I'+str(dst/'physics'),'-I'+str(model/'control'),
            src,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    return lib,dict(moduli_MPa=vals,prune=prune,changed=sorted(delta),controller_source=sha(model/'finish/continuous.cpp'),
         guard=sha(model/'control/load_guard.hpp'),observer=sha(src),table=sha(f),mechanics=sha(plant),binary=sha(lib),
         filter=sha(Path(__file__).resolve().parent/'检索/内壁.hpp')if prune else None)
def window(p,width):
    assert not p.stat().st_size%(8*width)
    return np.memmap(p,'<f8','r').reshape(-1,width)
def run(model,r,at,end,key,evidence,work,prune):
    assert not work.is_relative_to(model)and not work.is_relative_to(r)
    work.mkdir(exist_ok=True,parents=True);evidence.mkdir(exist_ok=True,parents=True)
    f=r/'finish';meter=r.with_name(r.name+'-meter');s=read(meter/'summary.json')
    assert s['evidence_sha']==sha(r/'result.json')
    m=read(r/'manifest.json');cfg=read(f/'request.json')
    assert cfg['policy']=='L'and cfg['sub']==4 and 0<at<end<len(cfg['actions'])
    for file,digest in read(r/'input.json')['source'].items():assert sha(model/file)==digest,file
    for name in ('trajectory.csv.at_'+str(at),'trajectory.csv.poses','trajectory.csv.forces','m2_steps.f64','request.json','trajectory.csv.guard'):
        assert sha(f/name)==m['finish/'+name]
    with (f/'trajectory.csv.forces').open()as fp:
        table=[x for x in csv.DictReader(fp)if int(x['index'])>=0]
    head=sum(int(x['steps'])for x in table if int(x['index'])<at)
    finish=sum(int(x['steps'])for x in table if int(x['index'])<end)
    if head%32:raise ValueError('select a station on the L decision clock')
    assert sha(meter/'2.f64')==s['stages']['finish']['file_sha256']
    initial=window(f/'m2_steps.f64',18)
    assert not initial[:head,14].any()and initial[head:finish,14].max()>0
    first=int((initial[:,14]>0).argmax());assert first>head+10
    label=f'{r.name}_{key}_{at}_{end-1}'
    a=work/label;a.mkdir()
    if shutil.disk_usage(a).free<305*2**30:raise OSError('300 GiB reserve')
    lib,stamp=compile_variant(model,key,a,end,prune)
    print(label,head,first,finish,stamp['moduli_MPa'],flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',J35_WINDOW_THREAD='1',
       PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='1')
    for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END'):env.pop(k,None)
    if (r/'orbit.json').is_file():env['F_ORBIT_LEDGER']=str(a/'orbit.f64')
    else:env.pop('F_ORBIT_LEDGER',None)
    sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',model,r,a,str(at),'4',lib],cwd=model,env=env,check=True)
    analyze(model,r,evidence,a,stamp,head,finish,first,at,end,key)
def analyze(model,r,dest,a,stamp,head,finish,first,at,end,key):
    f=r/'finish';meter=r.with_name(r.name+'-meter')
    record=read(a/'run.json');assert not record['warnings']
    seal=window(a/'thread.f64',18);sig=window(a/'2.f64',22);q=window(a/'trace.csv.poses',31)
    g=window(a/'trace.csv.guard',78)
    n=len(sig);assert n==len(q)==len(seal)and n>=first-head
    assert len(g)==n//32 and np.all(np.isfinite(sig))
    check=finish-head if key=='标称'else first-head
    if key=='标称':assert n==check
    items=[
     ('pressure.f64',meter/'pressure.f64',12),('thread.f64',f/'m2_steps.f64',18),
     ('trace.csv.poses',f/'trajectory.csv.poses',31),('2.f64',meter/'2.f64',22)]
    # For softer/harder branches only compare the shared unloaded prefix.
    def prefix(p,ref,offset,rows,k):
        expected=rows*k*8;h=hashlib.sha256()
        with p.open('rb')as a0,ref.open('rb')as b0:
            b0.seek(offset*k*8)
            while expected:
                block=a0.read(min(1<<20,expected));assert block and block==b0.read(len(block)),(p.name,expected)
                h.update(block);expected-=len(block)
        return h.hexdigest()
    proof={tag:prefix(a/tag,ref,head,check,width)for tag,ref,width in items}
    for name,k in [('guard',78),('ticks',29),('sensing',14),('allocation',24)]:
        proof[name]=prefix(a/('trace.csv.'+name),f/('trajectory.csv.'+name),head//32,check//32,k)
    assert not seal[:first-head,14].any()
    with (a/'trace.csv.forces').open()as fp:
        seq=[x for x in csv.DictReader(fp)if int(x['index'])>=0]
    assert len(seq)and seq[0]['index']==str(at)
    assert all(int(x['index'])<end for x in seq)
    report=dict(name=r.name,material=key,input=sha(r/'input.json'),model=sha(model/'model_provenance.json'),
        diagnostic=True,grade_assigned=False,controller_stop_code=record['code'],source=sha(Path(__file__)),
        observed=stamp,origin=sha(f/f'trajectory.csv.at_{at}'),request=sha(f/'request.json'),start=at,end_before=end,
        first_step=head,first_loaded_step=first,unloaded_reference_steps=first-head,same_prefix=check,
        checked_prefix=proof,rows=n,last_action=int(seq[-1]['index']),duration=n/7680.,clock_hz=7680,
        max_depth_mm=float(seal[:,16].max()),last_depth_mm=float(seal[-1,16]),min_pairs=float(seal[:,13].min()),
        max_seal_N=float(seal[:,14].max()),max_stop_N=float(seal[:,10].max()),max_thread_N=float(seal[:,9].max()),
        peak_N=sig[:,[19,13,7]].max(0).tolist(),alarms=[dict(index=int(x[1]),step=int(x[0]),code=int(x[71]))for x in g if x[71]],
        stored={k:sha(a/k)for k in ['2.f64','thread.f64','trace.csv.poses','trace.csv.forces','trace.csv.guard','pressure.f64']})
    indices=np.unique(np.r_[np.arange(0,n,32),n-1,np.argmax(seal[:,10]),np.argmax(seal[:,14]),np.argmax(seal[:,9]),np.argmax(sig[:,[19,13,7]],axis=0)])
    csvpath=dest/(a.name+'.csv')
    np.savetxt(csvpath,np.column_stack([indices+head,sig[indices,0],seal[indices][:,[16,13,14,9,10]],sig[indices][:,[19,13,7]]]),
       fmt='%.12g',delimiter=',',comments='',header='step,t_s,depth_mm,loaded_pairs,seal_sum_N,thread_sum_N,stop_sum_N,F1_N,F2_N,F3_N')
    report['series']=sha(csvpath)
    (dest/(a.name+'.json')).write_text(json.dumps(report,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    print(a.name,n,check,report['max_depth_mm'],report['max_stop_N'],report['alarms'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires checks')
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('model','run','evidence','work'):p.add_argument(s,type=Path)
    p.add_argument('--start',type=int,default=88);p.add_argument('--end-before',type=int,default=119)
    p.add_argument('--material',choices=['软','标称','硬'],required=True);p.add_argument('--original-index',action='store_true')
    d=p.parse_args();run(d.model.resolve(),d.run.resolve(),d.start,d.end_before,d.material,d.evidence.resolve(),d.work.resolve(),not d.original_index)
