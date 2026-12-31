"""Post hoc identification only. At two real support requests, contrast
the original command with a reduction to the existing lower eligibility
boundary. No votes, no withdrawal, no changes to the scored controller."""
from pathlib import Path
import datetime,ctypes,os,shutil,sys
from 封版 import read,sha
from 比对实参 import report,write
from 续到撤手 import once,run,table
choices=('recorded','reduce')
def diagnostic(source,choice):
    # At these checkpoints the preceding request is not in Station.
    # It is reconstructed from an existing controller log, never from
    # actual force/position. Compare 8 streams against the full original.
    key='    for(int j=at;j<count;j++){'
    s=once(source,key,'''    if(!at)throw std::runtime_error("checkpoint only");
    next_supported_test=true;
    for(int j=at;j<count;j++){
        if(j==at+3)return; // never open, decide or withdraw in this test''')
    if choice=='reduce':
        s=once(s,'const double follow=.55*std::tan(.29)/(.001*tripod::radius*tripod::mu);',
            'const double follow=table[COL*release.station+19]+3.*reference.sf;')
    return s
def places(U,v,t):
    g=U/v/'新策略/联试整程'
    return g/'整程'/t,g/'A/模型',U/'独立诊断'/v/t/'降载',report/v/'独立起步'/(t+'_降载登记.json')
def prepare(U,v,t):
    p,m,base,out=places(U,v,t);f=p/'finish'
    assert not base.exists() and not out.exists() and shutil.disk_usage(base.parent if base.parent.exists()else U).free>312*2**30
    marks=table(f/'trajectory.csv.qualification')
    forces=table(f/'trajectory.csv.forces')
    candidates=[]
    for prev,a in zip(marks,marks[1:]):
        if a['reduce_support']!='1':continue
        assert prev['request_support']=='1'and all(prev[n]=='0' for n in ('current','retry','stop','reverse_count','prior'))
        j=int(a['turn']);assert int(prev['turn'])==j-15 and a['prior']==a['stop']=='0'
        test=next(z for z in forces if int(z['index'])==j+2)
        assert int(test['act'])==5
        candidates.append((j,float(test['min_stop']),float(test['max_stop'])))
    trials=[next(j for j,a,b in candidates if b==0),next(j for j,a,b in candidates if a>0)]
    assert len(set(trials))==2
    snapshots=[f'finish/trajectory.csv.at_{j}'for j in trials]
    assert not any(int(a['index'])<=max(trials) and int(a['event'])>0 for a in table(f/'trajectory.csv.events'))
    src=base/'输入'/t;assets={}
    for k in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz',
              'harness.json','wire_contact.json','finish/request.json',*snapshots]:
        q=src/k;q.parent.mkdir(parents=True,exist_ok=True);q.symlink_to(p/k);assets[k]=sha(q)
    write(src/'manifest.json',assets)
    code='finish/continuous.cpp';pre=read(m.parent/'build.json');info={}
    for name in choices:
        branch=base/name;model=branch/'模型'
        shutil.copytree(m,model,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc'))
        (model/'bin').mkdir()
        for g in (m/'bin').glob('*.bvh'):(model/'bin'/g.name).symlink_to(g)
        assert all(sha(model/k)==h for k,h in pre['source'].items())
        a=read(m.parent/'build.json')
        (model/code).write_text(diagnostic((m/code).read_text(),name))
        a['source'][code]=a['changes'][code]=sha(model/code)
        write(branch/'build.json',a)
        info[name]=dict(build=sha(branch/'build.json'),code=sha(model/code))
    write(out,dict(source=sha(Path(__file__)),version=v,case=t,stations=trials,
        input=sha(p/'input.json'),model=sha(m.parent/'build.json'),assets=assets,arms=info,physical_score=False,
        question='Do the first recorded support requests before and after first seating change the target or measured load? Does a real reduction discriminate the two on wrist and bridge observations?',
        intervention='Clamp to the existing light load plus the existing 3 sigma axial margin instead of the theoretical chamfer ceiling, only after the moving window. Same motion, servo, controller, physics and protection otherwise.',
        end='After the unloading segment, before any opening or vote. Two different starting states, each compared to itself.',
        source_complete_at_setup=(p/'manifest.json').exists(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print(trials,sha(out))
def test(U,v,t,i,name):
    p,m,base,out=places(U,v,t);h=read(out);at=h['stations'][int(i)];src=base/'输入'/t
    assert h['source']==sha(Path(__file__))and sha(p/'input.json')==h['input']and sha(m.parent/'build.json')==h['model']
    assert read(src/'manifest.json')==h['assets']and all(sha(src/k)==r for k,r in h['assets'].items())
    branch=base/name;model=branch/'模型';assert sha(branch/'build.json')==h['arms'][name]['build']
    assert all(sha(model/k)==value for k,value in read(branch/'build.json')['source'].items())
    os.chdir(model);run(model,src,branch/f'记录{at}',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
    print(table(branch/f'记录{at}/trace.csv.reserve'))
if __name__=='__main__':
    assert __debug__;args=Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3]
    if sys.argv[4]=='prepare':prepare(*args)
    else:test(*args,*sys.argv[4:6])
