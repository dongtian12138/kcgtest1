"""Two equal-duration observations at an already executed verification.
Replay the existing proof stroke. Only after reaching 4 mm clearance,
compare the same wait with a roll to the observed cable sector midpoint.
No vote overrides, no new scoring and no subsequent attempt or withdrawal.
"""
from pathlib import Path
import sys,os,shutil,ctypes,datetime
from 封版 import ad,sha,read,origin
from 比对实参 import report,write
from 续到撤手 import once,run,table
from 重新取证 import resume
arms=('wait','center')
def change(s,name):
    s=resume(s)
    s=once(s,'if(at>0 && !torqued && j==at+51)return;','if(at>0 && j==at+6)return;')
    key='        if(open_test){N+=p.sys.hz;release.reset();}'
    s=once(s,key,key+'''
        const bool optical_check=open_test && verification>=0 && j==verification+5;
        double view_duration=0.;
        if(optical_check){
            // Take the original OPEN wrist-center duration from the table.
            for(int i=0;i<count;i++)if(table[i*COL]==8.)view_duration=table[i*COL+1];
            if(view_duration<=0.||!channel.valid)throw std::runtime_error("no open observation interval");
            N+=std::lround(view_duration/dt);
        }''')
    if name=='center':
        key='                else if(r[7]!=0.)a.goal[5]=start[5]+ramp*(window_start-start[5]);'
        s=once(s,key,key+'''
                else if(optical_check && age>r[1] && !reg.active && !bridge.bad){
                    a.goal[5]=start[5]+smooth((age-r[1])/view_duration)*(channel.center-start[5]);
                }''')
    return s
def paths(U,v,t):
    g=U/v/'新策略/联试整程'
    return g/'整程'/t,g/'A/模型',U/'独立诊断'/v/t/'开手回中',report/v/'独立起步'/(t+'_回中登记.json')
def prepare(U,v,t):
    p,m,home,out=paths(U,v,t);store=report/v/'地面';evidence=store/'整程'/(t+'.json');trial=read(evidence)
    views=store/'固定视线'/(t+'.json');obs=read(views)
    x,y=trial['regrasp'][-2:];at=int(y['turn']);op=at+5
    assert trial['grade']=='STOP_UNRESOLVED' and not trial['passed'] and not trial['mechanical_observation']
    assert x['original']==y['repeat']=='1'and x['release']==y['release']==y['work']=='0'
    assert y['views']=='0'and int(x['turn'])+15==at and not any(int(r['reacquire']) for r in trial['gap'])
    assert not any(int(z['event'])for z in trial['events'])
    assert all(trial['qualification'][-2][n]=='0'for n in ('request_support','prior','stop','reverse_count','retry'))
    diag=obs['samples'][-1];assert diag['open']==op and not any(diag['depth_differences'].values())
    assert not diag['original_pair']['optical_pair'] and diag['nominal_targets_only']['center']['simulated']['optical_pair']
    inputs=read(p/'manifest.json');assert sha(p/'manifest.json')==obs['trial']==trial['receipt']['trial_manifest']
    spec=read(p/'finish/request.json');duration,=[r[1]for r in spec['actions']if r[0]==8]
    assert spec['actions'][op][0]==3 and spec['actions'][op][4]==4.
    assert not home.exists()and not out.exists()and shutil.disk_usage(U).free>310.5*2**30
    information={};source=home/'输入'/t;snap=f'finish/trajectory.csv.at_{at}'
    for k in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json',snap]:
        d=source/k;d.parent.mkdir(parents=True,exist_ok=True);assert sha(p/k)==inputs[k]
        d.symlink_to(p/k);information[k]=inputs[k]
    write(source/'manifest.json',information);builds={}
    k='finish/continuous.cpp'
    for name in arms:
        path=home/name;model=path/'模型';b=read(m.parent/'build.json')
        shutil.copytree(m,model,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
        assert all(sha(model/n)==h for n,h in b['source'].items())
        (model/'bin').mkdir()
        for z in (m/'bin').glob('*.bvh'):(model/'bin'/z.name).symlink_to(z)
        (model/k).write_text(change((m/k).read_text(),name))
        b['source'][k]=b['changes'][k]=sha(model/k)
        write(path/'build.json',b);builds[name]=dict(source=sha(model/k),build=sha(path/'build.json'))
    write(out,dict(version=v,tag=t,station=at,observe=op,driver=sha(Path(__file__)),reader=sha(origin/'重新取证.py'),
        physical=sha(evidence),reference=sha(p/'manifest.json'),models=builds,station_files=information,reference_votes=[x,y],
        optical_screen=sha(views),duration=duration,source=sha(m.parent/'build.json'),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        intervention='Hold or center over the regular open wrist interval. Stop after the original opening logic including both quiet windows, before any next motion.',
        criterion='Match the registered motion prefix through 4 mm clearance. One pair of images per arm. Report exposure coverage, guard flags, contact forces, cable interaction, changes to the unmodified decision, and clearance.',
        from_tray=False,scored=False))
    print(t,at,op,duration,sha(out))
def execute(U,v,t,name):
    p,m,home,out=paths(U,v,t);a=read(out);z=home/name;src=home/'输入'/t
    assert name in arms and sha(Path(__file__))==a['driver'] and sha(origin/'重新取证.py')==a['reader']
    assert sha(p/'manifest.json')==a['reference'] and sha(m.parent/'build.json')==a['source']
    assert read(src/'manifest.json')==a['station_files']and all(sha(src/n)==h for n,h in a['station_files'].items())
    assert sha(z/'build.json')==a['models'][name]['build']
    model=z/'模型';assert all(sha(model/n)==h for n,h in read(z/'build.json')['source'].items())
    os.chdir(model);run(model,src,z/'记录',a['station'])
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(z/'记录/trace.csv.regrasp'));print(table(z/'记录/trace.csv.gap'))
if __name__=='__main__':
    assert __debug__;args=Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3]
    if sys.argv[4]=='prepare':prepare(*args)
    else:execute(*args,sys.argv[4])
