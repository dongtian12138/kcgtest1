"""Bounded continuation, same calibrated regrasp. No truth feedback and
no alteration of L's protection or approval predicates. Stop on exhausted
budget without escaping. Recheck the entire preceding diagnostic turn."""
from pathlib import Path
import os,sys,json,shutil,time,subprocess as sp,csv
import mujoco as mj
from 几何 import flags,once
from 同起点 import table,digest,sha,read
from 换握测高 import parent,base
def build(m,source,out):
    origin=source.parent;cfg=read(source/'policy.json')
    a=read(origin/'plan.json')
    assert a['model']==sha(m/'model_provenance.json') and cfg['lib']==sha(origin/'probe.so')
    assert a['patched']==sha(origin/'probe.cpp') and a['guard']==sha(origin/'load_guard.hpp')
    assert cfg['first']==cfg['at']+12 and cfg['target']==26.6 and cfg['press']==5.
    out.mkdir(parents=True)
    for k in ['overlap.o','plant.hpp','parallel.hpp','check.hpp','surface.hpp','station.hpp','crossing.hpp','load_guard.hpp','overlap.cu']:
        shutil.copyfile(origin/k,out/k)
    s=(origin/'probe.cpp').read_text()
    g=s.index('        if(j==at+21){');t=s.index('        if(j==at+6 || j==at+8',g)
    s=s[:g]+'''        if(j>first && j<=pivot+51 && (j-first)%15==6){
            if(torqued&&!release.passed)throw std::runtime_error("unconfirmed decision");
            if(!torqued){
                if(j==pivot+51 || j+14>=count-10)throw std::runtime_error("three-stroke budget");
                auto* v=scheduled.data()+(j+9)*COL;
                constexpr double span=17.5;
                if(v[0]!=6.||v[2]<span+delta)throw std::runtime_error("insufficient open corridor");
                v[1]*=std::sqrt(span/v[2]);v[2]=span;
            }
        }
'''+s[t:]
    for x,y in [
        ('j==pivot+15?light_press','(j==pivot+15||j==pivot+30||j==pivot+45)?light_press'),
        ('if(j==at+12 && mark.phase==2. && target_station>0.)','if((j==at+12||j==at+27||j==at+42) && mark.phase==2. && target_station>0.)'),
        ('if(j==at+8 || j==at+23){','if(j==at+8 || j==at+23 || j==at+38){'),
        ('        if(j==at+15){','        if(j==at+15 || j==at+30 || j==at+45){'),
    ]:s=once(s,x,y)
    assert s.count('j>=pivot+12 && j<=pivot+20 && target_station>tripod::barrel')==2
    s=s.replace('j>=pivot+12 && j<=pivot+20 && target_station>tripod::barrel','j>=pivot+12 && j<=pivot+50 && ((j-pivot-12)%15)<=8 && target_station>tripod::barrel')
    (out/'probe.cpp').write_text(s);sdk=Path(mj.__file__).resolve().parent
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(sdk/'include'),
        *['-I'+str(m/k)for k in ['finish','physics','control']],out/'probe.cpp',*flags(out),sdk/'libmujoco.so.3.3.7',
        '-Wl,-rpath,'+str(sdk),'-o',out/'probe.so'],check=True)
    a.update(parent=sha(origin/'plan.json'),lib=sha(out/'probe.so'),patched=sha(out/'probe.cpp'),sequence=sha(Path(__file__)))
    (out/'plan.json').write_text(json.dumps(a,ensure_ascii=False,indent=1)+'\n')
def extend(m,r,source,out):
    a=read(out/'plan.json');cfg=read(source/'policy.json')
    assert sha(out/'probe.so')==a['lib'] and a['manifest']==sha(r/'manifest.json') and sha(Path(__file__))==a['sequence']
    assert sha(m/'model_provenance.json')==a['model'] and sha(r/'input.json')==cfg['input']
    k=cfg['at']+15
    assert cfg['offset']==0. and not read(source/'run.json')['warnings']
    if shutil.disk_usage(out).free<310*2**30:raise OSError('300 GiB reserve')
    p=out/'sequence';p.mkdir();u=p/'source';u.mkdir();(u/'finish').mkdir()
    for f in ('start','harness.json','wire_contact.json','finish/request.json'):(u/f).symlink_to(r/f)
    station=source/f'trace.csv.at_{k}';shutil.copyfile(station,u/'finish'/f'trajectory.csv.at_{k}')
    env=dict(os.environ,J35_OPEN_PHASE_DEG='0',J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(p/'bearing.f64'),
        J35_REGISTRATION_MM=str(cfg['target']),J35_ORIGIN_TURN=str(cfg['at']),J35_COMMAND_N=str(cfg['press']),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for h in ('PYTHONPATH','PYTHONOPTIMIZE','PYTHONHOME','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LOWER_BAND','J35_SINGLE_TEST'):env.pop(h,None)
    cfg.update(first=k,trial='sequence',station=sha(station),lib=a['lib'],parent=sha(source/'policy.json'),max_turns=3,once=False)
    (p/'policy.json').write_text(json.dumps(cfg,indent=1)+'\n')
    clock=time.monotonic()
    sp.run([sys.executable,'-Bu',Path(parent.__file__).resolve(),'child',m,u,p,str(k),out/'probe.so'],env=env,cwd=m,check=True)
    status=read(p/'run.json');print('sequence',k,status['decision'],time.monotonic()-clock,flush=True)
    assert not status['warnings'] and status['decision'] in ('recorded','guard released','release not verified','insufficient grip reserve','rim unconfirmed','transfer inconclusive','no thread acquisition','unconfirmed decision','three-stroke budget','reverse request')
def check(source,dest):
    p=dest/'sequence';cfg=read(p/'policy.json');turn=cfg['first']
    sub=table(source/'trace.csv.forces')
    head=sum(int(r['steps'])for r in sub if int(r['index'])<turn)
    n=sum(int(r['steps'])for r in sub if int(r['index'])>=turn)
    begin=int(table(source/'trace.csv.qualification')[-1]['step'])-n
    assert begin%32==0
    out={}
    for f,w,stride in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.poses',31,1),('trace.csv.mesh',4,1),('bearing.f64',9,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32)]:
        x=digest(source/f,(begin//stride)-(begin-head)//stride,n//stride,w)
        y=digest(p/f,0,n//stride,w)
        assert x==y,f;out[f]=x
    assert table(source/'trace.csv.qualification')[-1]==table(p/'trace.csv.qualification')[0]
    (p/'matched.json').write_text(json.dumps(dict(steps=n,cut=begin,ref=cfg['parent'],streams=out),indent=1)+'\n')
    print('matched',n,len(out),flush=True)
if __name__=='__main__':
    assert __debug__
    m,r,s,w=[Path(t).resolve()for t in sys.argv[1:5]]
    if not (w/'plan.json').exists():build(m,s,w)
    if not (w/'sequence/run.json').exists():extend(m,r,s,w)
    check(s,w)
