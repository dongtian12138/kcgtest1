"""Paired one-stroke diagnostic following an actual L permit.
Record both L votes unchanged. Withhold escape, repeat the standard open
regrip and compare two positions WITHIN the original angular corridor.
Never used as a full-assembly trial or permission to move a real robot.
"""
from pathlib import Path
import argparse,os,json,csv,sys,subprocess as sp,shutil
from 整程 import sha,read,base
import mujoco as mj
def one(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
def build(model,w):
    sdk=Path(mj.__file__).resolve().parent
    assert mj.__version__=='3.3.7'
    cpp=(model/'finish/continuous.cpp').read_text()
    loop='    for(int j=at;j<count;j++){'
    cpp=one(cpp,loop,'''    const double delta=std::stod(std::getenv("J35_OPEN_PHASE_DEG"));
    std::vector<double> scheduled;
    std::ofstream diag(std::string(log)+".plan");
    diag<<"action,time_s,sweep_deg,open_angle_rad,phase_deg"<<std::endl;
'''+loop+'''
        if(j==at+6){
            if(!release.passed || !torqued || j+15>=count-10)
                throw std::runtime_error("no candidate or insufficient remaining stroke");
            scheduled.assign(table,table+count*COL);
            auto* v=scheduled.data()+(at+15)*COL;
            constexpr double span=12.+5.5;
            if(v[0]!=6. || delta<0. || v[2]<span+delta || scheduled[(at+8)*COL+7]<span+delta)
                throw std::runtime_error("insufficient open corridor");
            v[1]*=std::sqrt(span/v[2]);
            v[2]=span;table=scheduled.data();
            // A veto only. L recorded and evaluated the original release
            // including the protective supervision before entering here.
            torqued=false;release.passed=false;
        }
        if(j==at+21)return;''')
    key='            window_start=channel.center+sense*.5*r[7]*rad;'
    cpp=one(cpp,key,key+'''
            if(j==at+8){
                if(sense<0.)throw std::runtime_error("reverse request");
                window_start-=delta*rad;
                diag<<j<<','<<r[1]<<','<<r[7]<<','<<std::setprecision(16)<<window_start<<','<<delta<<std::endl;
            }''')
    key='        Vec start=a.goal;'
    cpp=one(cpp,key,'''        if(j==at+15){
            if(mode!=6 || r[2]<=0. || r[2]>17.500000001)throw std::runtime_error("changed recovery stroke");
            diag<<j<<','<<r[1]<<','<<r[2]<<','<<a.goal[5]<<','<<delta<<std::endl;
        }
'''+key)
    (w/'probe.cpp').write_text(cpp)
    lib=w/'probe.so'
    sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-O3','-ffp-contract=off',
            '-I'+str(sdk/'include'),*['-I'+str(model/q)for q in ['finish','physics','control']],
            str(w/'probe.cpp'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',str(lib)],check=True)
    return lib
def child(model,r,q,j,so):
    p=base/'程序/峰段复核.py'
    sys.path.insert(0,str(p.parent))
    wrapper=p.read_text()
    # Record the original exit code and text even for negative decisions.
    key="if rc and msg.value!=b'rotation exhausted':raise ValueError(msg.value)"
    wrapper=one(wrapper,key,"if rc and not msg.value: raise ValueError('missing exit reason')")
    ns=dict(__name__='probe',__file__=str(p))
    exec(compile(wrapper,str(p),'exec'),ns)
    ns['run'](model,r,q,int(j),4,so)
def prepare(model,r,w):
    m=read(r/'manifest.json');src=read(r/'input.json')['source'];j=read(model/'model_provenance.json')
    assert j['prestep_axial']['closing_friction'] and j['registered_L']['policy']=='L' and not (r/'orbit.json').exists()
    for h,digest in src.items():assert sha(model/h)==digest,h
    record=read(base/'验证/L定版/撤手条件'/(r.name+'.json'))
    assert record['actual']['result']==sha(r/'result.json') and record['actual']['manifest']==sha(r/'manifest.json')
    assert record['model']==sha(model/'model_provenance.json')
    at=record['actual']['approved'][-1]['turn'];assert at>0
    for x in ['trajectory.csv.at_'+str(at),'trajectory.csv.forces','trajectory.csv.qualification','request.json']:
        assert sha(r/'finish'/x)==m['finish/'+x]
    req=read(r/'finish/request.json')
    assert req['sub']==4 and [v[0]for v in req['actions'][at:at+21]]==[6,0,5,2,0,3,2,0,3,0,2,3,12,4,0,6,0,5,2,0,3]
    w.mkdir(parents=True)
    lib=build(model,w)
    provenance=dict(at=at,source=sha(model/'finish/continuous.cpp'),station=sha(r/'finish'/f'trajectory.csv.at_{at}'),
        model=record['model'],manifest=record['actual']['manifest'],wrapper=sha(base/'程序/峰段复核.py'),experiment=sha(Path(__file__)),
        patched=sha(w/'probe.cpp'),lib=sha(lib),rate=7680,scored=False)
    (w/'plan.json').write_text(json.dumps(provenance,indent=1)+'\n')
    print('compiled',r.name,at,flush=True)
def run(model,r,w,mode):
    assert mode in ('repeat','offset')
    a=read(w/'plan.json');lib=w/'probe.so';q=w/mode
    assert sha(lib)==a['lib'] and sha(w/'probe.cpp')==a['patched'] and sha(Path(__file__))==a['experiment']
    assert a['wrapper']==sha(base/'程序/峰段复核.py') and a['manifest']==sha(r/'manifest.json') and a['model']==sha(model/'model_provenance.json')
    assert a['station']==sha(r/'finish'/('trajectory.csv.at_'+str(a['at'])))
    if shutil.disk_usage(w).free<310*2**30:raise OSError('300 GiB reserve')
    q.mkdir()
    env=dict(os.environ,J35_OPEN_PHASE_DEG='7.5' if mode=='offset' else '0',J35_WINDOW_THREAD='1',
             J35_BEARING_LOG=str(q/'bearing.f64'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT'):env.pop(k,None)
    sp.run([sys.executable,'-Bu',Path(__file__).resolve(),'child',model,r,q,str(a['at']),lib],env=env,cwd=model,check=True)
    status=read(q/'run.json')
    print(r.name,mode,status,flush=True)
    assert not status['warnings']
    if status['code'] and status['decision']not in ['guard released','release not verified','insufficient grip reserve','no thread acquisition',
        'rim unconfirmed','transfer inconclusive','arm travel','no handoff','reverse request','changed recovery stroke','insufficient open corridor']:
        raise RuntimeError(status)
if __name__=='__main__':
    if not __debug__:raise SystemExit('requires assertions')
    if sys.argv[1]=='child':
        child(*[Path(a)for a in sys.argv[2:5]],sys.argv[5],Path(sys.argv[6]))
    else:
        ap=argparse.ArgumentParser(description=__doc__)
        ap.add_argument('mode',choices=['prepare','repeat','offset'])
        for f in ('model','trial','folder'):ap.add_argument(f,type=Path)
        a=ap.parse_args();args=(a.model.resolve(),a.trial.resolve(),a.folder.resolve())
        if a.mode=='prepare':prepare(*args)
        else:run(*args,a.mode)
