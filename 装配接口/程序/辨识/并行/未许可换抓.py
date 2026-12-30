"""Repeat one *already scheduled* L regrasp after a non-permit.
Use preserved L poses and guards only to audit the intervening steps.
Refuse the intervention if the prior grip grants escape or hits a guard.
"""
from pathlib import Path
import os,sys,csv,json,shutil,time,hashlib,subprocess as sp
import mujoco as mj
import numpy as np
from 同起点 import read,sha,digest,table
from 几何 import flags,once,prepare
from 换握测高 import parent
def make(m,r,ref,w,turn):
    origin=read(ref/'plan.json')
    assert origin['patched']==sha(ref/'probe.cpp') and origin['guard']==sha(ref/'load_guard.hpp')
    assert sha(m/'finish/continuous.cpp')==origin['source']
    data=read(r/'manifest.json');case=read(r/'input.json')
    assert case['policy']=='L' and not (r/'orbit.json').exists()
    for k,v in case['source'].items():assert v==sha(m/k)
    prev=turn-15;f=r/'finish'
    for k in ['start/live.mjb','start/carry.npz','start/arm.mjb','finish/request.json','finish/trajectory.csv.sensing','finish/trajectory.csv.guard',
              'finish/trajectory.csv.qualification','finish/trajectory.csv.at_'+str(prev),'finish/trajectory.csv.forces']:
        assert sha(r/k)==data[k],k
    vote=next(x for x in table(f/'trajectory.csv.qualification')if int(x['turn'])==prev)
    if vote['current']!='0':raise ValueError('expected unsuccessful preceding turn')
    a=read(f/'request.json')['actions']
    assert [i[0]for i in a[prev:turn+6]]==[6,0,5,2,0,3,2,0,3,0,2,3,12,4,0,6,0,5,2,0,3]
    w.mkdir(parents=True);prepare(m,w)
    text=(ref/'probe.cpp').read_text()
    location='    const int first=at;'
    text=once(text,location,'''    // The stock snapshot contains the previous controller commands
    // but not the separate reverse counter. Reconstruct only from those
    // commands, never from the true nut rotation or a stored qualification.
    for(int i=0;i<at;++i)if(table[i*COL]==6. && out[i*COL+16]<0.){
        ++reversed_sectors;reverse_done=true;
    }
    // This adapter is only for an established forward grip after any
    // back-off has already been resolved and consumed.
    for(int i=at-1;i>=0;--i)if(table[i*COL]==6.){
        if(out[i*COL+16]<=0.)throw std::runtime_error("unresolved preceding turn");
        break;
    }
'''+location)
    text=once(text,'j==at+6 && (!release.passed || !torqued)','j==at+6 && (release.passed || torqued)')
    text=once(text,'            if(j==at+6){torqued=false;release.passed=false;}','            // Leave the preceding non-permit untouched.')
    (w/'probe.cpp').write_text(text);shutil.copyfile(ref/'load_guard.hpp',w/'load_guard.hpp')
    sdk=Path(mj.__file__).resolve().parent;assert mj.__version__=='3.3.7'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off','-I'+str(sdk/'include'),
                *['-I'+str(m/u)for u in ['finish','physics','control']],w/'probe.cpp',*flags(w),sdk/'libmujoco.so.3.3.7',
                '-Wl,-rpath,'+str(sdk),'-o',w/'probe.so'],check=True)
    entry=dict(at=prev,source=sha(m/'finish/continuous.cpp'),station=sha(f/f'trajectory.csv.at_{prev}'),model=sha(m/'model_provenance.json'),
        manifest=sha(r/'manifest.json'),wrapper=sha(Path(parent.__file__)),experiment=sha(Path(__file__)),patched=sha(w/'probe.cpp'),lib=sha(w/'probe.so'),
        device=sha(w/'overlap.o'),guard=sha(w/'load_guard.hpp'),template=sha(ref/'plan.json'),rate=7680,scored=False)
    (w/'plan.json').write_text(json.dumps(entry,ensure_ascii=False,indent=1)+'\n')
def run(m,r,w):
    v=read(w/'plan.json');at=v['at'];p=w/'shoulder5'
    assert v['lib']==sha(w/'probe.so') and v['model']==sha(m/'model_provenance.json')
    if shutil.disk_usage(w).free<310*2**30:raise OSError('300 GiB reserve')
    p.mkdir();env=dict(os.environ,J35_OPEN_PHASE_DEG='0',J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(p/'bearing.f64'),
        J35_REGISTRATION_MM='26.6',J35_ORIGIN_TURN=str(at),J35_COMMAND_N='5',J35_SINGLE_TEST='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for h in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LOWER_BAND'):env.pop(h,None)
    policy=dict(name=r.name,at=at,first=at,station=v['station'],input=sha(r/'input.json'),lib=v['lib'],trial='shoulder5',target=26.6,press=5.,offset=0.,once=True,scored=False)
    (p/'policy.json').write_text(json.dumps(policy,indent=1)+'\n')
    t=time.monotonic()
    sp.run([sys.executable,'-Bu',Path(parent.__file__).resolve(),'child',m,r,p,str(at),w/'probe.so'],env=env,cwd=m,check=True)
    print(time.monotonic()-t,read(p/'run.json'),flush=True)
def check(r,w):
    v=read(w/'plan.json');at=v['at'];p=w/'shoulder5';f=r/'finish'
    src=table(f/'trajectory.csv.forces');expected=[x for x in src if at<=int(x['index'])<at+12]
    actual=table(p/'trace.csv.forces')
    if len(expected)!=12 or expected!=actual[:12]:raise AssertionError('previous action or return not reproduced')
    pos=sum(int(a['steps'])for a in src if 0<=int(a['index'])<at)
    n=sum(int(a['steps'])for a in expected)
    record=read(p/'run.json');assert not record['warnings']
    assert record['decision'] in ('recorded','guard released','release not verified','insufficient grip reserve','rim unconfirmed','transfer inconclusive','no thread acquisition')
    audit={}
    for kind,width in [('guard',78),('sensing',14)]:
        size=(pos+n)//32-pos//32;h=digest(f/('trajectory.csv.'+kind),pos//32,size,width)
        assert h==digest(p/('trace.csv.'+kind),0,size,width),kind
        audit[kind]=dict(rows=size,sha=h)
    x=next(u for u in table(f/'trajectory.csv.qualification')if int(u['turn'])==at)
    assert x==table(p/'trace.csv.qualification')[0]and x['current']=='0'
    (p/'paired.json').write_text(json.dumps(dict(signals=audit,steps=n,prior_vote=x),indent=1)+'\n')
    print(pos,n,audit)
if __name__=='__main__':
    assert __debug__
    m,r,ref,w=[Path(v).resolve()for v in sys.argv[1:5]];turn=int(sys.argv[5])
    if not (w/'plan.json').is_file():make(m,r,ref,w,turn)
    if not(w/'shoulder5/run.json').is_file():run(m,r,w)
    check(r,w)
