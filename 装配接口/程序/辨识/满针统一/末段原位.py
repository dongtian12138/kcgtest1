"""Replay just the final torque transition of one grip. No grade, no
change to the P74/P75 assemblies, no inputs from the future. Validate all
stored signals with an unchanged controller before testing a new law."""
from 同抓 import from_probe,closed_rows
from 试段 import *
from 临界复算 import insert,sources
from 起点与独立整程 import diff
from 指令 import once
import time

def library(v,mode):
    ref=tool(v,mode).parent
    src=insert((ref/'slice.cpp').read_text())
    src=once(src,'advance,rotation,jam,previous_ramp,removed,brake_start,carrying,carry_until,',
        '''advance,rotation,jam,previous_ramp,removed,brake_start,returned,carrying,carry_until,
               prior_delta,bridge_delta,reacquiring,lost_load,fresh_share,renew_ticks,
               shared_room,unsettled_grip,high_effort,tripod::recontact,tripod::fresh_proof,
               tripod::flat_finish,clear_origin,lowest_arm,view_target,''')
    src=once(src,'(i==61440 || i==69120 || i==71040)','(i>=24960 && i%1920==0)')
    src=once(src,'if(j==at+1 && i+1==p.sys.hz/10)return;',
             'if(j==at && i+1==std::stoi(std::getenv("LOCAL_LAST_STEP")))return;')
    m=cmodel(v);x=D/v/'末段原位库'/mode;x.mkdir(exist_ok=True,parents=True)
    target=x/'transient.cpp';lib=x/'transient.so';card=x/'构建.json'
    assert 'J35_BOUNDARY_IO'in src and 'LOCAL_DIAGNOSTIC_OFFSET'in src
    with (x/'lock').open('a')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not lib.exists():
            target.write_text(src)
            sdk=Path(mj.__file__).resolve().parent;assert mj.__version__=='3.3.7'
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic',
                '-I'+str(ref),'-I'+str(m/'finish'),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),
                '-I'+str(m/'physics'),'-I'+str(m/'control'),target,sdk/'libmujoco.so.3.3.7',
                '-Wl,-rpath,'+str(sdk),*flags(m/'finish'),'-o',lib],check=True)
        assert src==target.read_text()
        stamp=dict(base=read(ref/'build.json'),code=sha(target),lib=sha(lib))
        if card.exists():assert read(card)==stamp
        else:write(card,stamp)
    return lib,stamp

def paths_for(v,t,j,mode,start):
    k=Path('末段原位')/f'{t}_{j}'/(mode+'_'+str(start))
    return D/v/k,O/v/k.with_suffix('.json')

def test(v,t,ancestor,left,right,j,base,mode,start):
    assert mode.isidentifier()and base.isidentifier()
    coast=int(os.getenv('EXTRA_COAST','0'))
    assert coast in [0,1] and (coast==0 or (start>0 and mode!=base))
    assert (start==0 and mode==base)or(start>=24960 and start%1920==0)
    _,_,parent,offset,nreverse,file,source=from_probe(v,t,ancestor,left,right,j,j,base)
    ref,doc=paths_for(v,t,j,base,0);dest,note=paths_for(v,t,j,mode+('_coast'if coast else ''),start)
    d=dest/'记录';m=cmodel(v);p,g,o=paths(v,t)
    source_id=sha(source.parent/'登记.json')
    assert parent['case']==t and not parent['scored']
    assert read(source.parent/'登记.json')['program']['mode']==base
    trial_summary=read((O/source.parent.relative_to(D)).with_suffix('.json'))
    assert not trial_summary['scored'] and trial_summary['receipt']==sha(source/'receipt.json')
    f=lines(source/'trace.csv.forces')
    length=int(next(y['steps']for y in f if int(y['index'])==j))
    assert 0<=start<length and length%32==0
    assert file.name=='trace.csv.at_'+str(j) and file.stat().st_size>8192
    guard=ref/'记录/trace.csv'
    if start:
        seed=read(doc)
        assert seed['identical'] and seed['station']==sha(file)and seed['parent']==source_id and seed['length']==length
        for ext in ('','.run','.ctrl'):
            saved=Path(str(guard)+'.dynamic_'+str(start)+ext)
            assert sha(saved)==seed['states'][saved.name]
        if mode!=base:
            back=read(paths_for(v,t,j,base,start)[1])
            assert back['identical']and back['parent']==source_id and sha(file)==back['station']
    safety(D,305)
    assert not d.exists()and not note.exists()
    binary,stamp=library(v,mode)
    if mode==base:assert stamp['base']==trial_summary['entry']['program']
    path=dest/t;inputs={}
    for name,key in parent['inputs'].items():
        if 'trajectory.csv.'in name:continue
        x=path/name;x.parent.mkdir(parents=True,exist_ok=True);x.symlink_to(p/name)
        assert sha(x)==key;inputs[name]=key
    x=path/'finish'/('trajectory.csv.at_'+str(j));x.parent.mkdir(exist_ok=True,parents=True)
    x.symlink_to(file);inputs[str(x.relative_to(path))]=sha(file)
    reg=dest/'登记.json';write(reg,dict(v=v,t=t,mode=mode,program=stamp,start=start,j=j,
        base=base,parent=source_id,inputs=inputs,scored=False,applied=sha(Path(__file__)),
        extra_coast=coast,reversed_before=nreverse,registered_at=now()))
    d.mkdir()
    os.environ.update(J35_WINDOW_THREAD='1',J35_SLICE=str(nreverse),J35_LAST_SLICE=str(j+coast),
        LOCAL_DIAGNOSTIC_OFFSET=str(start),LOCAL_DIAGNOSTIC_SEED=str(guard),LOCAL_DIAGNOSTIC_LAG='0',LOCAL_LAST_STEP=str(length+7680))
    begin=time.monotonic()
    call(m,path,d,j,binary)
    elapsed=time.monotonic()-begin
    assert not read(d/'run.json')['warnings']
    shots={}
    for name,n,div in sources:
        src=closed_rows(v,source/name,n);added=raw(d/name,n)
        if div==1:i=offset+start
        else:i=int(np.searchsorted(src[:,0],added[0,0]))
        earlier=src[i:i+(length-start)//div]
        same=diff(earlier,added)
        assert len(earlier)==(length-start)//div and len(added)>0
        shots[name]=dict(same=same,available=len(added),reference=len(earlier),
            digest=sha(d/name),source=hashlib.sha256(memoryview(earlier)).hexdigest())
    exact=all(q['digest']==q['source']for q in shots.values())
    a=raw(d/'2.f64',22);h=raw(d/'thread.f64',18);q=raw(d/'trace.csv.guard',78)
    assert len(a)==len(h) and np.all(np.isfinite(a))and np.all(np.isfinite(h))
    events=lines(d/'trace.csv.events')
    out=dict(scored=False,identical=exact,station=sha(file),parent=source_id,log=sha(reg),length=length,
        mode=mode,base=base,step=start,recorded=len(a),through=j+coast,streams=shots,
        states={s.name:sha(s)for s in d.glob('trace.csv.dynamic_*')},
        seconds=elapsed,reasons=events,stop_N=float(h[-1,10]),depth_mm=float(h[-1,16]),
        fixture=bool(np.any(a[:,[9,15,21]])),peak_N=a[:,[19,13,7]].max(0).tolist(),
        peak_risk=q[:,[60,59,58]].max(0).tolist())
    print(mode,start,len(a),'matched',[n['same']for n in shots.values()],round(elapsed,2),'s',len(events),
          np.round(out['peak_N'],2),np.round(out['peak_risk'],3),round(out['stop_N'],3),flush=True)
    if mode==base:assert exact
    write(note,out)
if __name__=='__main__':
    assert __debug__
    v,t,ancestor,l,r,j,base,mode,step=sys.argv[1:]
    test(v,t,ancestor,int(l),int(r),int(j),base,mode,int(step))
