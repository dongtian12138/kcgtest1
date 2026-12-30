"""Check the entire period up to the first L decision and the open regrip.
Reference is the pre-existing CPU continuation validated against the hashes
of the original assembly. Optional extra mesh channel is paired separately.
Neither a matching decision nor an exit code is an assembly grade.
"""
import argparse,csv,json,sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from 校正保持 import digest,files
from 整程 import sha,base,read
def table(file):
    with file.open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
def reference(trial,ref,dst):
    ev=base/'验证/L定版/保持起点'/(trial.name+'.json')
    proof=read(ev);step=proof['cut_step'];j=proof['station']
    case=trial/'finish'
    assert sha(trial/'manifest.json')==proof['manifest']
    m=read(trial/'manifest.json')
    for f in ['trajectory.csv.qualification','trajectory.csv.forces','trajectory.csv.at_'+str(j)]:
        assert sha(case/f)==m['finish/'+f]
    assert sha(case/f'trajectory.csv.at_{j}')==proof['station_sha']
    vote,=[r for r in table(case/'trajectory.csv.qualification')if int(r['turn'])==j]
    assert vote['current']=='1'
    end=int(vote['step']);n=end-step
    streams={}
    for k,(_,name,width,stride) in files.items():
        check=proof['streams'][k]
        assert check['columns']==width and digest(ref/name,0,check['same_rows'],width)==check['shared']
        cnt=end//stride-step//stride
        streams[name]=dict(rows=cnt,cols=width,stride=stride,hash=digest(ref/name,0,cnt,width),reference=check['shared'])
    streams['trace.csv.mesh']=dict(rows=n,cols=4,stride=1,hash=digest(ref/'trace.csv.mesh',0,n,4),reference='separate CPU repeat')
    assert len(streams)==7
    rec=dict(name=trial.name,step=step,at=j,stop=end,steps=n,evidence=sha(ev),station=proof['station_sha'],expected=vote,streams=streams,model=proof['model'])
    p=dst/'参照';p.mkdir(parents=True,exist_ok=True);k=p/(trial.name+'.json')
    if k.exists():assert rec==read(k)
    else:k.write_text(json.dumps(rec,indent=1)+'\n')
    print(trial.name,'reference',j,step,end,n)
def audit(tag,w,mode,dst):
    rec=read(dst/'参照'/(tag+'.json'))
    a=read(w/'plan.json');p=w/mode
    assert a['at']==rec['at'] and a['station']==rec['station'] and a['model']==rec['model']
    assert a['patched']==sha(w/'probe.cpp') and a['lib']==sha(w/'probe.so')
    if 'device'in a:
        assert a['device']==sha(w/'overlap.o')
        assert a['extra']['相交.cu']==sha(w/'overlap.cu') and a['extra']['并行接口.hpp']==sha(w/'parallel.hpp')
    rows={}
    for f,v in rec['streams'].items():
        h=digest(p/f,0,v['rows'],v['cols']);assert h==v['hash'],f
        rows[f]=h
    vote=table(p/'trace.csv.qualification')
    assert vote[0]==rec['expected']
    origin=p/('trace.csv.at_'+str(rec['at']))
    elapsed=None
    if len(vote)==1 and not (p/'run.json').exists():
        # Actual observed wall interval, including time waiting to be scheduled.
        elapsed=round((p/'trace.csv.qualification').stat().st_mtime-origin.stat().st_mtime,3)
        assert elapsed>0
    label=('CUDA_'if 'device'in a else 'CPU_')+mode
    item=dict(name=tag,mode=label,code=sha(Path(__file__)),source=a,streams=rows,first_vote=vote[0],elapsed_s=elapsed,
              physics_steps=rec['steps'],packets=rec['streams']['trace.csv.guard']['rows'],pass_claimed=False)
    dst.mkdir(exist_ok=True,parents=True);save=dst/(tag+'_'+label+'.json')
    if save.exists():
        old=read(save)
        if item['elapsed_s']is None:item['elapsed_s']=old['elapsed_s']
        assert item==old
    else:save.write_text(json.dumps(item,ensure_ascii=False,indent=1)+'\n')
    print(tag,label,len(rows),'streams matched',rec['steps'],'steps',item['elapsed_s'])
def compare(trial,dirs,dst):
    rec=read(dst/'参照'/(trial.name+'.json'))
    start=rec['step'];k=rec['at']+8
    end=rec['stop']
    req=read(trial/'finish/request.json')
    for j in (k-2,k-1):
        assert req['actions'][j][0]in (2,0)
        end+=round(7680*req['actions'][j][1])
    out={}
    for f,v in rec['streams'].items():
        n=end//v['stride']-start//v['stride']
        signatures=[digest(p/f,0,n,v['cols'])for p in dirs]
        assert len(set(signatures))==1,f
        out[f]=dict(rows=n,sha=signatures[0])
    rec0=dict(case=trial.name,through=end,steps=end-start,index=k,groups=[p.name for p in dirs],streams=out)
    (dst/(trial.name+'_开手前.json')).write_text(json.dumps(rec0,indent=1)+'\n')
    print(trial.name,'pre-rotation matched',end-start)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['trial','ref','results','dst']:p.add_argument(arg,type=Path)
    a=p.parse_args();t=a.trial;root=a.results
    reference(t,a.ref,a.dst)
    arms=[]
    for w in (root/t.name,root/'测高'/t.name):
        if not (w/'plan.json').is_file():continue
        for mode in ('repeat','offset','lower','offset_lower'):
            if (w/mode).is_dir():
                audit(t.name,w,mode,a.dst);arms.append(w/mode)
    if len(arms)>1:compare(t,arms,a.dst)
