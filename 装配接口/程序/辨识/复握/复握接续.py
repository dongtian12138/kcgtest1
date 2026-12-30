"""Continue an already executed diagnostic from a measured high grip.
No new acceptance bit or parameter adjustment. Re-evaluate the previous
grip in its entirety and compare against the prior experiment. A warm start
never generates a scored tray trial, regardless of the resulting motion.
"""
import sys,json,os,shutil
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 同起点 import read,sha,table,digest
from 几何 import once
from 续到撤手 import run
from 整段复核 import latch
def build(parent,model):
    recipe=read(parent.parent/'build.json')
    assert recipe['horizon']==2 and not model.exists()
    for k,h in recipe['source'].items():assert sha(parent/k)==h
    shutil.copytree(parent,model,ignore=shutil.ignore_patterns('bin','*.pyc','__pycache__'))
    cpp=model/'finish/continuous.cpp'
    s=once(cpp.read_text(),'    int shoulder=-1,observed_strokes=0;','''    // Registration memory is saved inside the live controller memory.
    // This diagnostic can resume only an ordinary forward grip with no
    // pending release or unresolved reversal from the preceding stroke.
    if(!at || torqued || release.passed || !mark.high || !mark.bearing ||
       mark.chosen!=26.6 || reg.active || table[at*COL]!=6. || table[at*COL+2]<=0.)
        throw std::runtime_error("unregistered prior grip");
    for(int k=0;k<at;k++)if(table[k*COL]==6. && out[k*COL+16]<0.)
        throw std::runtime_error("earlier reversal not represented");
    int shoulder=at,observed_strokes=0;''')
    # At most two fresh grips after recreating the frozen anchor stroke.
    cpp.write_text(s)
    recipe['source']['finish/continuous.cpp']=recipe['changes']['finish/continuous.cpp']=sha(cpp)
    recipe['restart_driver']=sha(Path(__file__));recipe['original']=sha(parent.parent/'build.json')
    (model.parent/'build.json').write_text(json.dumps(recipe,indent=1,ensure_ascii=False)+'\n')
def prepare(z,tag):
    e=z/'新策略/终检版';v=tag.split('_')[0]
    branch=e/'提前'/v/tag;model=e/'接续'/v/'模型';dst=model.parent/tag;origin=z/'记录'/tag
    receipt=read(branch/'receipt.json')
    assert receipt['source']==sha(origin/'manifest.json')and receipt['build']==sha(branch.parent/'build.json')
    assert read(branch/'run.json')['decision']=='diagnostic open boundary'
    ordinary=table(branch/'trace.csv.regrasp')
    assert not any(int(q['original'])or int(q['release'])or int(q['repeat'])for q in ordinary)
    last=ordinary[-1];at=int(last['turn']);assert at>receipt['station']and int(last['open'])==at+5
    assert not table(branch/'trace.csv.events') and all(int(q['reverse_count'])==0 for q in table(branch/'trace.csv.qualification'))
    assert all(int(q[k])==0 for q in table(branch/'trace.csv.qualification')[:-1] for k in ['request_support','retry','stop'])
    if not model.exists():build(branch.parent/'模型',model)
    if not(dst/'receipt.json').exists():
        assert read(model.parent/'build.json')['restart_driver']==sha(Path(__file__))
    else:
        assert read(dst/'receipt.json')['build']==sha(model.parent/'build.json')
    if not (dst/'receipt.json').is_file():
        tmp=model.parent/'输入'/tag
        tmp.mkdir(parents=True,exist_ok=True);(tmp/'finish').mkdir(exist_ok=True)
        manifest=read(origin/'manifest.json')
        files={}
        for name in ['start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','harness.json','wire_contact.json','finish/request.json']:
            src=origin/name;link=tmp/name
            assert sha(src)==manifest[name],name
            link.parent.mkdir(exist_ok=True,parents=True)
            if not link.exists():link.symlink_to(src)
            assert link.resolve()==src and sha(link)==manifest[name]
            files[name]=manifest[name]
        key='finish/trajectory.csv.at_'+str(at)
        src=branch/('trace.csv.at_'+str(at))
        if not (tmp/key).exists():(tmp/key).symlink_to(src)
        assert (tmp/key).resolve()==src
        files[key]=sha(src)
        # Distinct inventory for the partial scenario, never the original
        # result manifest. Both raw source digests are carried forward.
        (tmp/'manifest.json').write_text(json.dumps(files,indent=1)+'\n')
        (tmp/'parent.json').write_text(json.dumps(dict(station=at,snapshot=sha(src),
           branch_receipt=sha(branch/'receipt.json'),original=sha(origin/'manifest.json'),scored=False),indent=1)+'\n')
        os.chdir(model);run(model,tmp,dst,at)
        import ctypes as ct
        out=ct.CDLL(None).fflush;out.argtypes=[ct.c_void_p];out.restype=ct.c_int
        if out(None):raise OSError('flush action observers')
    verify(z,tag)
def verify(z,tag):
    e=z/'新策略/终检版';v=tag.split('_')[0];branch=e/'提前'/v/tag;dst=e/'接续'/v/tag
    receipt=read(dst/'receipt.json');at=receipt['station'];rows=table(branch/'trace.csv.forces')
    offset=sum(int(r['steps'])for r in rows if int(r['index'])<at)
    end=sum(int(r['steps'])for r in rows);n=end-offset;assert n>0
    checks={}
    for k,w in [('thread.f64',18),('2.f64',22),('trace.csv.poses',31),('trace.csv.mesh',4),('bearing.f64',9),('pressure.f64',12),('trace.csv.guard',78),('trace.csv.sensing',14)]:
        start,count=offset,n
        if w in (78,14):
            m=np.memmap(branch/k,'<f8','r').reshape(-1,w)
            start=int(np.flatnonzero(m[:,1]==at)[0]);count=len(m)-start
        h=digest(branch/k,start,count,w);b=digest(dst/k,0,count,w)
        assert h==b,(k,h,b)
        checks[k]=dict(shared=count,sha=h,offset=start)
    assert table(dst/'trace.csv.regrasp')[0]==table(branch/'trace.csv.regrasp')[-1]
    assert table(dst/'trace.csv.qualification')[0]==table(branch/'trace.csv.qualification')[-1]
    record=dict(case=tag,station=at,episode=receipt,source=sha(branch/'receipt.json'),previous_steps=n,matched=checks,
        earlier=sha(branch/('trace.csv.at_'+str(at))),scored=False,controller=sha(dst.parent/'模型/finish/continuous.cpp'),
        adapter=read(dst.parent/'build.json')['restart_driver'],votes=table(dst/'trace.csv.regrasp'),guard=table(dst/'trace.csv.events'),status=read(dst/'run.json'),
        summary=latch(dst,at),script=sha(Path(__file__)))
    out=here.parents[2]/'验证/换抓/接续';out.mkdir(exist_ok=True,parents=True)
    (out/(tag+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(tag,'recreated',n,'steps',record['status']['decision'],record['summary']['peak_finger_F123_N'])
if __name__=='__main__':
    assert __debug__;prepare(Path(sys.argv[1]).resolve(),sys.argv[2])
