"""Branch at a saved pre-dwell boundary in a bounded, instrumented trial.
First prove immutable sensor, actuator and contact prefixes on the matching
program. Never used at launch or for full-length validation."""
from 试段 import *
def run(v,t,outer,parent,start,last,mode):
    d=D/v;p,g,o=paths(v,t);src=d/'同抓'/outer/parent/idname(t,start,last)
    orig=src/'记录';before=read(src/'登记.json');assert not before['scored']
    assert read(orig/'receipt.json')['registration']==sha(src/'登记.json')
    j=start+1;file=orig/f'trace.csv.rest_{j}';ctx=Path(str(file)+'.ctrl')
    assert ctx.is_file() and file.is_file()
    key=idname(t,j,last)
    archive=O/v/'卸载段'/outer/parent
    note=archive/mode/(key+'.json')
    if parent!=mode:
        evidence=read(archive/parent/(key+'.json'))
        assert evidence['source']==sha(file) and evidence['control_state']==sha(ctx)
        assert evidence['exact']and not evidence['scored']
    out=d/'卸载段'/outer/parent/mode/key;root=out/t;work=out/'记录'
    assert not (work/'run.json').exists()
    safety(d,307)
    lib=tool(v,mode)
    program=read(lib.parent/'build.json')
    component=lib.parent/'slice.cpp'
    assert 'J35_BOUNDARY_IO'in component.read_text()
    template=src/t;files={}
    for k,value in before['signals'].items():
        if 'trajectory.csv.at_' in k:continue
        f=root/k;f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():f.symlink_to(template/k)
        assert sha(f)==value;files[k]=value
    new=root/'finish'/f'trajectory.csv.at_{j}'
    for q,b in [(new,file),(Path(str(new)+'.ctrl'),ctx)]:
        if not q.exists():q.symlink_to(b)
        assert sha(q)==sha(b);files[q.name]=sha(b)
    assert 'trial.scene'not in component.read_text()
    record=dict(version=v,case=t,parent=parent,mode=mode,start=j,stop=last,comparator=sha(src/'登记.json'),clock=now(),
        inputs=files,program=program,scored=False,trial=sha(Path(__file__)))
    write(out/'登记.json',record)
    work.mkdir()
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE=str(before.get('reverse',0)))
    print('non-scored',parent,mode,j,last,flush=True)
    call(cmodel(v),root,work,j,lib)
    baseline=lines(orig/'trace.csv.forces')
    n=sum(int(w['steps'])for w in baseline if 0<=int(w['index'])<j)
    W=raw(work/'trace.csv.guard',78);X=raw(orig/'trace.csv.guard',78)
    first=int(np.searchsorted(X[:,0],W[0,0]));assert first==n//32
    streams={}
    for name,width,stride in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        x=raw(work/name,width);b=raw(orig/name,width)[n//stride:];size=min(len(x),len(b))
        diff=np.flatnonzero((x[:size].view('u8')!=b[:size].view('u8')).any(1))
        prefix=int(diff[0])if len(diff)else size
        streams[name]=dict(prefix=prefix,n=len(x),old=len(b),sha=sha(work/name),equal=prefix==len(x)==len(b))
    exact=all(a['equal']for a in streams.values())
    F=raw(work/'2.f64',22);H=raw(work/'thread.f64',18)
    trace=lines(work/'trace.csv.forces');votes=lines(work/'trace.csv.regrasp')
    permit=any(int(i['release'])for i in votes)
    short=bool(permit and trace[-1]['index']=='-1'and (H[-23040:,9:11]>0.).all()and (H[-23040:,13]==128).all()
         and (H[-23040:,14]>0).all()and not F[-23040:,[4,10,16,9,15,21]].any())
    pose=read(work/'run.json')
    doc=dict(source=sha(file),control_state=sha(ctx),candidate=mode,scored=False,config=sha(out/'登记.json'),comparison=streams,
        exact=exact,alerts=lines(work/'trace.csv.events'),release=votes,trial=lines(work/'trace.csv.qualification'),clear3=short,
        min_seat=float(H[:,10].min()),depth=float(H[-1,16]),end_force=float(H[-1,10]),peak=F[:,[19,13,7]].max(0).tolist(),
        total=len(F),message=pose['decision'])
    write(note,doc)
    print(mode,'exact',exact,'same',streams['2.f64']['prefix'],'of',len(F),'alerts',len(doc['alerts']),'highest',max(doc['peak']),'end',doc['end_force'],'release',permit,short)
    if parent==mode:assert exact
if __name__=='__main__':assert __debug__;run(*sys.argv[1:5],*map(int,sys.argv[5:7]),sys.argv[7])
