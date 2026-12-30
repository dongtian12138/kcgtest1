"""Test whether two independent grips can be scheduled in either order.
The first valid loaded grip requests another test, never departure. A
pair still needs a positive L vote, two valid transfers, a positive work
test on the second grip, working grip reserve and two compatible views.
"""
import sys,os,json,math,shutil
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 几何 import once
from 同起点 import table,read,sha,digest
from 续到撤手 import run
from 整段复核 import latch
def prepare(s,d):
    meta=read(s.parent/'build.json')
    assert meta['horizon'] is None and not d.exists() and shutil.disk_usage(s).free>311*2**30
    for k,h in meta['source'].items():assert sha(s/k)==h
    shutil.copytree(s,d,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    path=d/'finish/continuous.cpp';a=path.read_text()
    a=once(a,'    int shoulder=-1;', '''    int shoulder=-1;
    // Recover only the registration flag for an already measured shoulder.
    // On a fresh experiment at=0, this leaves the ordinary trigger intact.
    if(at && mark.high && mark.bearing && mark.chosen==26.6)shoulder=at;
    bool prior_vote=false;
    std::ofstream pair_log(std::string(log)+".candidate");
    pair_log<<"open,turn,valid_work,old_approval,reserved,verify,release"<<std::endl;''')
    k='            const bool second=retry && valid && robust && !ambiguous && work &&'
    a=once(a,k,'''            const bool fresh_work=valid && robust && work &&
                  !altered_probe && !reject_traction && !uncertain && !ambiguous;
            const bool second=retry && (prior_vote || ok) && valid && robust && !ambiguous && work &&''')
    k='            if(ok && verification<0){'
    a=once(a,k,'''            const bool reserve_pair=verification<0 && (ok || fresh_work);
            pair_log<<j<<','<<release.station<<','<<fresh_work<<','<<ok<<','<<reserve_pair
                   <<','<<retry<<','<<second<<std::endl;
            if(reserve_pair){
                prior_vote=ok;''')
    k='        if(j>=3)channels.application=0.;'
    a=once(a,k,'''        if(verification>=0 && j==verification-2 && shoulder!=verification)
            throw std::runtime_error("transfer inconclusive");
'''+k)
    a=once(a,'''            // Leave both original logs intact. A first positive vote is
            // required. The repeated proof is a fresh grip and full measured
            // transfer, not a relabelled lever sign on the first stroke.''','''            // The two grips have distinct transfer tests. A full original
            // approval is required within this pair. A measurement on
            // just one grip can only schedule, never authorize, withdrawal.''')
    path.write_text(a)
    meta['source']['finish/continuous.cpp']=meta['changes']['finish/continuous.cpp']=sha(path)
    meta.update(pair_driver=sha(Path(__file__)),pair_parent=sha(s.parent/'build.json'))
    for k,h in meta['source'].items():assert sha(d/k)==h
    (d.parent/'build.json').write_text(json.dumps(meta,indent=1,ensure_ascii=False)+'\n')
def test(z,v,tag):
    root=z/'新策略';e=root/'终检版';prev=e/'提前/A'/tag;role=e/'双抓/A'
    m=role/'模型';trial=z/'记录'/tag if (z/'记录'/tag).exists()else e/'整程'/tag
    original=read(prev/'receipt.json');assert original['source']==sha(trial/'manifest.json')
    assert original['build']==sha(prev.parent/'build.json')
    labels=table(prev/'trace.csv.regrasp')
    trigger=next(x for x in labels if x['valid']==x['balanced']==x['work']=='1')
    at=int(trigger['turn'])
    assert not any(int(r['original'])or int(r['release'])for r in labels if int(r['turn'])<=at)
    assert not any(int(r[k])for r in table(prev/'trace.csv.qualification')if int(r['turn'])<at
                   for k in ('retry','stop','reverse_count','request_support','current','ambiguous'))
    assert not any(int(r['index'])<at for r in table(prev/'trace.csv.events'))
    dest=role/tag;f=role/'来源'/tag
    if not m.is_dir():prepare(root/'提前整程/A/模型',m)
    if not (dest/'receipt.json').is_file():
        sources=read(trial/'manifest.json');index={}
        for k in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','finish/request.json','harness.json','wire_contact.json']:
            path=f/k;path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():path.symlink_to(trial/k)
            assert path.resolve()==trial/k and sha(path)==sources[k]
            index[k]=sources[k]
        s=prev/f'trace.csv.at_{at}';n=f'finish/trajectory.csv.at_{at}'
        if not (f/n).exists():(f/n).symlink_to(s)
        assert (f/n).resolve()==s;index[n]=sha(s)
        (f/'manifest.json').write_text(json.dumps(index,indent=1)+'\n')
        os.chdir(m);run(m,f,dest,at)
        import ctypes
        flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
        if flush(None):raise OSError('observer synchronization')
    data=table(prev/'trace.csv.forces')
    start=sum(int(q['steps'])for q in data if 0<=int(q['index'])<at)
    # Until the new wrist command starts the entire regrasp is the same.
    stop=sum(int(q['steps'])for q in data if 0<=int(q['index'])<at+15);proof={}
    for k,w in [('thread.f64',18),('trace.csv.poses',31),('2.f64',22),('bearing.f64',9),
               ('pressure.f64',12),('trace.csv.mesh',4),('trace.csv.sensing',14),('trace.csv.guard',78)]:
        first,count=start,stop-start
        if w in (78,14):
            import numpy as np
            a=np.memmap(prev/k,'<f8','r').reshape(-1,w)
            first=int(np.flatnonzero(a[:,1]==at)[0]);count=int(np.flatnonzero(a[:,1]==at+15)[0])-first
        h=digest(prev/k,first,count,w)
        assert h==digest(dest/k,0,count,w),k
        proof[k]=dict(offset=first,count=count,sha=h)
    log=table(dest/'trace.csv.candidate');assert log[0]['reserved']=='1' and log[0]['old_approval']=='0'and log[0]['release']=='0'
    assert all(r['old_approval']=='1' and r['verify']=='1'and r['valid_work']=='1'for r in log if r['release']=='1')
    assert table(dest/'trace.csv.qualification')[0]==next(r for r in table(prev/'trace.csv.qualification')if int(r['turn'])==at)
    doc=dict(case=tag,initial=at,scored=False,source=sha(prev/'receipt.json'),driver=sha(Path(__file__)),replay=read(dest/'receipt.json'),
        common=proof,samples=stop-start,decision=read(dest/'run.json')['decision'],gates=log,contacts=latch(dest,at+15),
        votes=table(dest/'trace.csv.regrasp'),guard=table(dest/'trace.csv.events'),original=table(dest/'trace.csv.qualification'))
    out=v/'双抓';out.mkdir(exist_ok=True,parents=True)
    (out/(tag+'.json')).write_text(json.dumps(doc,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(doc['decision'],doc['samples'],doc['contacts']['peak_finger_F123_N'],doc['contacts']['after_release_stop_N'])
if __name__=='__main__':
    assert __debug__;test(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
