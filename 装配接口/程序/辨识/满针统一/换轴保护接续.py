"""Continue a local post-turn branch. Use identical controller and physical
state, and require the complete overlap to be byte exact. Read-only w.r.t.
all tray runs. Never promote a partial recovery to a tray result."""
from 轴系接触复读 import *
from 临界复算 import sources

def begin(t,entry,through,turn,last):
    assert entry<=turn and turn+5<=through<last<=turn+35
    v='P77';src,h=loc(t,entry,through);d=buffer(src)
    parent=read(h);member=read(src/'登记.json')
    assert member==parent['registered']and not parent['last']['allowed']and not parent['scored']
    assert parent['first_change']['j']<turn and not parent['first_change']['positive_grip_steps']
    assert member['policy']['control']==spec('P78')['assembly']['finish/cable_view.py']
    new,report=loc(t,turn+1,last)
    assert not new.exists() and not report.exists()
    deploy=spec('P78');m=cmodel(v);m0=spec(v)
    for name in ('finish/continuous.cpp','control/load_guard.hpp','finish/station.hpp','physics/coupling.hpp','finish/evaluate.py'):
        assert deploy['assembly'][name]==m0['assembly'][name]
    lib=directly_bounded(v,'exact');meta=read(lib.parent/'build.json')
    assert meta['program']==deploy['assembly']['finish/continuous.cpp']
    source=paths(member['base'],t)[0]
    stamp=d/f'trace.csv.rest_{turn+1}';assert stamp.stat().st_size>8192
    q=read(source/'finish/request.json');assert q['actions'][turn+1][0]==0
    assert q['corridor']['parameters']==member['policy']['original']
    original=[x for x in parent['stage']if x['j']==turn][0];offset=original['end']
    assert offset<parent['steps']and parent['stage'][-1]['j']==through
    assert not any(r['record']=='turn' and float(r['command_deg'])<0. for r in lines(d/'trace.csv.policy')if int(r['index'])<=turn)
    assert all(sha(d/f)==r['sha'] for f,r in parent['signals'].items())
    safety(D,304.5)
    ram=Path('/dev/shm')
    assert shutil.disk_usage(ram).free>4*2**30
    assert int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])>12*2**20
    new.mkdir(parents=True)
    inputs=new/'输入'
    for fn,digest in member['inputs'].items():
        if 'trajectory.csv.at_'in fn:continue
        assert sha(source/fn)==digest
        if fn=='finish/request.json':continue
        target=inputs/fn;target.parent.mkdir(exist_ok=True,parents=True);target.symlink_to(source/fn)
    for extra in ('','.ctrl'):
        path=Path(str(stamp)+extra);target=inputs/'finish'/(f'trajectory.csv.at_{turn+1}'+extra)
        shutil.copy2(path,target)
        assert sha(target)==sha(path)
    q['corridor']['parameters']=member['policy']['steering']
    write(inputs/'finish/request.json',q)
    from 轴系短段 import steering
    sys.path[:0]=[str(m/'finish'),str(m)]
    assert steering(m,source,'axes')[0].tolist()==q['corridor']['parameters']
    rec=dict(v=v,t=t,source=sha(h),control=meta,offset=offset,entry=entry,through=through,turn=turn,last=last,
             previous_case=member['base'],registration=sha(src/'登记.json'),script=sha(Path(__file__)),time=now(),
             correction=member['policy']['control'],scored=False,from_tray=False,
             files={p.relative_to(inputs).as_posix():sha(p)for p in inputs.rglob('*')if p.is_file()})
    write(new/'登记.json',rec)
    data=Path(tempfile.mkdtemp(prefix='axis-j599-',dir=ram))
    write(new/'暂存.json',dict(dir=str(data)))
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE=str(member['reverse']))
    print('ungraded continuation',t,turn+1,last,offset,flush=True)
    call(m,inputs,data,turn+1,lib)
    assert all(sha(inputs/k)==a for k,a in rec['files'].items())
    print(read(data/'run.json')['decision'],flush=True)

def inspect_segment(t,entry,through,turn,last):
    v='P77';src,h=loc(t,entry,through);d=buffer(src)
    old=read(h);top,doc=loc(t,turn+1,last);post=buffer(top);reg=read(top/'登记.json')
    assert reg['source']==sha(h)and not old['scored'] and not reg['scored']
    off=reg['offset']
    assert read(post/'run.json')['warnings']==[]
    start=raw(post/'trace.csv.guard',78)[0,0]
    original=raw(d/'trace.csv.guard',78)
    packet=int(np.searchsorted(original[:,0],start))
    sig={}
    for label,w,step in sources:
        z=off if step==1 else packet
        a=raw(d/label,w)[z:];b=raw(post/label,w)
        assert len(b)>=len(a)>0 and np.array_equal(a.view('u8'),b[:len(a)].view('u8')),label
        sig[label]=dict(common=len(a),start=z,total=len(b),sha=sha(post/label))
    x=raw(post/'2.f64',22);h2=raw(post/'thread.f64',18);q=raw(post/'trace.csv.poses',31)
    states=lines(post/'trace.csv.forces');fs=[r for r in states if int(r['index'])>=0 and int(r['steps'])>0]
    assert states[0]['index']==str(turn+1) and len(x)==len(h2)==len(q)
    ends=np.cumsum([int(r['steps'])for r in fs]);assert len(x)==ends[-1]
    votes=[r for r in lines(post/'trace.csv.regrasp')if int(r['release'])]
    tail=h2[-23040:]
    held=bool(votes and states[-1]['index']=='-1'and int(states[-1]['steps'])==23040 and (tail[:,9:11]>0).all()
        and (tail[:,13]==128).all()and (tail[:,14]>0).all() and not x[-23040:,[4,10,16,9,15,21]].any())
    guard=lines(post/'trace.csv.events')
    drives=[];k=0
    for r,end in zip(fs,ends):
        if int(r['act'])==6:
            drives.append(dict(j=int(r['index']),depth_mm=float(r['depth1']),advance_mm=float(r['depth1'])-float(r['depth0']),
                motion_deg=float(np.degrees(float(r['spin1'])-float(r['spin0']))),peak_N=x[k:end,[19,13,7]].max(0).tolist()))
        k=int(end)
    record=dict(v=v,t=t,prototype=sha(top/'登记.json'),source=reg['source'],scored=False,reader=sha(Path(__file__)),
        controls=reg['control'],signals=sig,observed=read(post/'run.json')['decision'],steps=len(q),
        matched=len(q[:sig['2.f64']['common']]),turns=drives,past_and_repeat_peak_N=np.maximum(x[:,[19,13,7]].max(0),old['peak_N']).tolist(),
        votes=votes,events=guard,retained3=held,min_stop_3s_N=float(tail[:,10].min())if held else None,
        end_stop_N=float(h2[-1,10]),end_depth_mm=float(h2[-1,16]),fixture_steps=int(np.any(x[:,[21,15,9]]>0.,axis=1).sum()))
    print(t,held,record['matched'],len(q),record['min_stop_3s_N'],record['past_and_repeat_peak_N'],[r['index']for r in guard],flush=True)
    record['geometry']=shell(v,t,post,q,ends)
    print('distal clearance bound',record['geometry']['lower_mm'],flush=True)
    write(doc,json.loads(json.dumps(record,allow_nan=False,default=lambda x:x.item())))
if __name__=='__main__':
    assert __debug__
    op,t=sys.argv[1:3];assert op in ('begin','inspect_segment')
    globals()[op](t,*map(int,sys.argv[3:]))
