"""Compare a BVH traversal shortcut from the exact logged stations.
All additional commands are diagnostics. No model or controller file in the
registered run path is modified. Keep output comparisons byte-by-byte."""
import csv,sys,json,os,hashlib,subprocess as sp,tempfile,argparse,time,resource
from pathlib import Path
import mujoco as mj,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from 整程 import sha,base,read
def changed(text,k,v):
    if text.count(k)!=1:raise ValueError(k)
    return text.replace(k,v)
def instrument(original):
    s=changed(original,'#include "axis_filter.hpp"','#include "axis_filter.hpp"\n#include "内壁.hpp"')
    s=changed(s,'    separating::Cylinder filter;','    separating::Cylinder filter;\n    guide_bvh::Prune guide_search;')
    return changed(s,'kit::drive(m,d);mj_step1(m,d);','kit::drive(m,d);guide_search.step1(m,d,filter);')
def build(work,b):
    sdk=Path(mj.__file__).resolve().parent
    assert mj.__version__=='3.3.7'
    src=b/'finish';raw=(src/'continuous.cpp').read_text()
    entry='    for(int j=at;j<count;j++){'
    raw=changed(raw,entry,'    int remaining_probe=std::atoi(std::getenv("SAMPLE_COUNT"));\n'+entry)
    # Return just before the NEXT motion step. All clocks (including the
    # 240 Hz feedback writer at the bottom of the prior iteration) have run.
    point='            p.step(a.carried);'
    raw=changed(raw,point,"""
            if(remaining_probe--==0){
                std::printf("visited %lld %lld\\n",p.guide_search.calls,p.guide_search.retained);
                return;
            }
"""+point)
    target=work/'internal.cpp';target.write_text(raw)
    lib=work/'step.so'
    (work/'plant.hpp').write_text(instrument((src/'plant.hpp').read_text()))
    sp.run(['g++','-O3','-march=native','-std=c++17','-ffp-contract=off','-fPIC','-shared',
          '-I'+str(sdk/'include'),'-I'+str(here),*['-I'+str(b/j)for j in ['finish','physics','control']],
          target,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',lib],check=True)
    return lib
def scan(f,k):
    return np.memmap(f,'<f8','r',shape=(f.stat().st_size//(8*k),k))
def equal(path,raw,i,n,k):
    assert path.stat().st_size==n*k*8,(path.name,path.stat().st_size,n*k*8)
    assert raw.stat().st_size>=(i+n)*k*8
    check=hashlib.sha256()
    with path.open('rb')as x,raw.open('rb')as y:
        y.seek(i*k*8)
        while chunk:=x.read(1<<20):
            assert chunk==y.read(len(chunk)),(path.name,x.tell())
            check.update(chunk)
    return dict(rows=n,width=k,sha=check.hexdigest())
def run(work,b,r,at,count,dest,lib):
    meter=r.with_name(r.name+'-meter');f=r/'finish'
    start=f/('trajectory.csv.at_'+str(at))
    assert start.is_file()
    with (f/'trajectory.csv.forces').open()as stream:
        rows=[a for a in csv.DictReader(stream)if a.get('max_thread')and int(a['index'])>=0]
    before=sum(int(a['steps'])for a in rows if int(a['index'])<at)
    assert len(scan(f/'trajectory.csv.poses',31))>before+count and count%32==0
    assert sha(b/'model_provenance.json')==read(meter/'registration.json')['model']
    inp=read(r/'input.json')
    for k,v in inp['source'].items():assert sha(b/k)==v
    env=dict(os.environ,J35_WINDOW_THREAD='1',SAMPLE_COUNT=str(count),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for k in ('PYTHONPATH','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END'):env.pop(k,None)
    wd=work/(r.name+'_'+str(at));wd.mkdir()
    if (r/'orbit.json').exists():env['F_ORBIT_LEDGER']=str(wd/'orbit.f64')
    else:env.pop('F_ORBIT_LEDGER',None)
    begin=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    process=sp.run([sys.executable,'-Bu',base/'程序/短窗复核.py','--internal',b,r,wd,str(at),'4',lib],
        env=env,cwd=b,stdout=sp.PIPE,check=True)
    cost=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime-begin
    check=[line.split()for line in process.stdout.decode().splitlines()if line.startswith('visited ')]
    assert len(check)==1 and int(check[0][1])==count,(check,count)
    assert not read(wd/'run.json')['warnings']
    proof={}
    for channel,path,width in [('2.f64',meter/'2.f64',22),('thread.f64',f/'m2_steps.f64',18),('pressure.f64',meter/'pressure.f64',12),('trace.csv.poses',f/'trajectory.csv.poses',31)]:
        proof[channel]=equal(wd/channel,path,before,count,width)
    for channel,width in [('guard',78),('ticks',29),('allocation',24),('sensing',14)]:
        proof[channel]=equal(wd/('trace.csv.'+channel),f/('trajectory.csv.'+channel),before//32,count//32,width)
    note=dict(name=r.name,at=at,start=before,count=count,program=sha(Path(__file__)),filter=sha(here/'内壁.hpp'),
              assembly=sha(b/'model_provenance.json'),motion=sha(b/'finish/continuous.cpp'),input=sha(r/'input.json'),
              anchor=sha(start),identical=proof,wall_cells=930,mean_cells=int(check[0][2])/count,
              child_cpu_seconds=cost,decision_reclassified=False)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(wd.name+'.json')).write_text(json.dumps(note,indent=1,allow_nan=False)+'\n')
    print(wd.name,count,'records match',round(note['mean_cells'],1),'of',note['wall_cells'],round(cost,2),'cpu',flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    ps=argparse.ArgumentParser(description=__doc__)
    ps.add_argument('model',type=Path);ps.add_argument('out',type=Path)
    ps.add_argument('parts',nargs='+',help='trial-path,station,count')
    a=ps.parse_args()
    with tempfile.TemporaryDirectory()as t:
        w=Path(t);model=a.model.resolve();lib=build(w,model)
        for q in a.parts:
            case,station,number=q.rsplit(',',2)
            run(w,model,Path(case).resolve(),int(station),int(number),a.out.resolve(),lib)
