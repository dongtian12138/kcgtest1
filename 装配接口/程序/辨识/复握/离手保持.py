"""An independent continuation for the recorded ground release. Resume at
the last saved withdrawal station. Accept only when the official continuous
trajectory up to its original final state is reproduced byte for byte.
The primary result and the primary holding period are never overwritten.
"""
from pathlib import Path
import sys,os,subprocess as sp,shutil,json,csv
import numpy as np,mujoco as mj
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[1]),str(here.parent/'并行')]
from 保持复核 import HZ,measures,matrix
from 整程 import read,sha
from 同起点 import digest,table
from 峰段复核 import run
from 几何 import flags,once
def library(m,p):
    f=m/'finish';s=(f/'continuous.cpp').read_text()
    key='        int mode=int(r[0]),N=std::lround(r[1]/dt);'
    extra='        if(j==count-1){if(mode!=9 || N!=24576)throw std::runtime_error("unexpected hold"); N+=57*p.sys.hz;}'
    changed=once(s,key,key+'\n'+extra)
    cpp=p/'observe.cpp';cpp.write_text(changed)
    sdk=Path(mj.__file__).resolve().parent
    so=p/'observe.so'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-I'+str(f),'-O3','-ffp-contract=off',
       '-I'+str(sdk/'include'),'-I'+str(m/'physics'),'-I'+str(m/'control'),cpp,sdk/'libmujoco.so.3.3.7',
       '-Wl,-rpath,'+str(sdk),*flags(f),'-o',so],check=True)
    return so
def evaluate(e,tag,o):
    m=e/tag.split('_')[0]/'模型';t=e/'整程'/tag;meter=t.with_name(t.name+'-meter');b=t/'finish'
    original=read(t/'result.json');check=read(meter/'checked.json');manifest=read(t/'manifest.json')
    assert check['native_rc']==0 and original['hold']['steps']==3*HZ==23040
    assert check['original_result']==sha(t/'result.json') and check['manifest']==sha(t/'manifest.json')
    assert sha(m/'finish/continuous.cpp')==read(meter/'registration.json')['controller']
    records=table(b/'trajectory.csv.forces');n=sum(int(k['steps'])for k in records if int(k['index'])>=0)
    at=max(int(p.name.split('_')[-1])for p in b.glob('trajectory.csv.at_*'))
    file=b/f'trajectory.csv.at_{at}';assert sha(file)==manifest['finish/'+file.name]
    assert at>max(int(q['turn'])for q in table(b/'trajectory.csv.qualification'))
    assert table(b/'trajectory.csv.departure')[-1]['observed']=='CLEAR'
    start=sum(int(q['steps'])for q in records if 0<=int(q['index'])<at)
    assert n-start>=3*HZ
    p=e/'延长'/tag
    if not(p/'run.json').is_file():
        assert not p.exists() and shutil.disk_usage(e).free>310*2**30
        p.mkdir(parents=True);so=library(m,p)
        os.environ.update(J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(p/'bearing.f64'))
        print('station',at,'join',start,'pre-existing',n-start,'extra',57*HZ,flush=True)
        run(m,t,p,at,4,so)
        # The C++ digit logger is thread-local and remains open on return.
        # Synchronize all C streams before checking the recorded row counts.
        import ctypes as ct
        flush=ct.CDLL(None).fflush
        flush.argtypes=[ct.c_void_p];flush.restype=ct.c_int
        if flush(None):raise OSError('cannot flush native observer')
    result=read(p/'run.json');assert result['code']==0 and not result['warnings']
    streams={}
    for k,src,col,stride in [('thread.f64',b/'m2_steps.f64',18,1),('2.f64',meter/'2.f64',22,1),('bearing.f64',meter/'bearing.f64',9,1),('pressure.f64',meter/'pressure.f64',12,1),
        *[('trace.csv.'+k,b/('trajectory.csv.'+k),c,s)for k,c,s in [('guard',78,32),('sensing',14,32),('poses',31,1),('mesh',4,1)]]]:
        w=n//stride-start//stride;ref=matrix(src,col);u=matrix(p/k,col)
        assert len(u)==w+57*HZ//stride,(k,len(u),w)
        a=digest(src,len(ref)-w,w,col);h=digest(p/k,0,w,col)
        streams[k]=dict(common=w,sha=h,source=a,matched=a==h,total=len(u),full=sha(p/k))
    assert all(i['matched'] for i in streams.values()),[k for k,v in streams.items()if not v['matched']]
    x=matrix(p/'thread.f64',18)[-60*HZ:]
    a=matrix(p/'trace.csv.poses',31)[-60*HZ:,30]
    windows,quarters=measures(x[:,[9,10,11,12,13,14,16]],np.rad2deg(a-a[0]),read(m/'model_provenance.json')['metal_pairs'])
    fingers=matrix(p/'2.f64',22)[-60*HZ:]
    fixture=np.count_nonzero(np.any(fingers[:,[21,15,9]]>0.,axis=1))
    hand=np.count_nonzero(np.any(fingers[:,[16,10,4]]>0.,axis=1))
    gaps=matrix(p/'pressure.f64',12)[-60*HZ:,3]
    cable=np.fromfile(p/'cable_hand.f64','<f8').reshape(-1,40)
    wire=np.count_nonzero(cable[:,0]>fingers[0,0]-1.e-8)
    q=dict(case=tag,score_unchanged=original['outcome'],evidence=sha(t/'result.json'),start_station=at,first_step=start,
           shared_steps=n-start,rows=60*HZ,source=sha(m/'finish/continuous.cpp'),held=sha(p/'observe.cpp'),lib=sha(p/'observe.so'),
           streams=streams,windows=windows,fixture_steps=fixture,hand_steps=hand,wire_touches=wire,open_force_N=float(gaps.max()),
           observed=bool(windows[-1]['supported'] and fixture==hand==wire==0 and gaps.max()<1.e-8),program=sha(Path(__file__)))
    o.mkdir(exist_ok=True,parents=True)
    with (o/(tag+'.csv')).open('w')as tab:
        rows=csv.DictWriter(tab,fieldnames=quarters[0].keys(),lineterminator='\n');rows.writeheader();rows.writerows(quarters)
    q['samples']=sha(o/(tag+'.csv'))
    (o/(tag+'.json')).write_text(json.dumps(q,indent=1,ensure_ascii=False,allow_nan=False,default=lambda t:t.item())+'\n')
    print('observed',q['observed'],windows[-1],flush=True)
if __name__=='__main__':
    assert __debug__;evaluate(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())
