"""Extend an ungraded recovery test on its own binary. Compare the full
post-turn-to-release overlap at integration rate. The time limit bounds
the number of prospective grasps only. No passed segment is grafted."""
from 试段 import *
from 临界复算 import sources
def w_match(r,src):
    assert len(r['channels'])==6
    return all(sha(src/k)==y['sha']for k,y in r['channels'].items())

def run(v,t,previous,mode,entry,up_to,grip,end,buffer=False):
    assert entry<=grip and up_to>=grip+5 and up_to<end
    p,g,o=paths(v,t);s=Path('同抓')/previous/mode/idname(t,entry,up_to)
    if previous=='dynamic':
        k,=list((D/v/'跨抓'/mode).glob(f'{t}_{entry}_*_{up_to}'))
        s=k.relative_to(D/v)
    if previous=='slice':
        s=Path('试段')/mode/idname(t,entry,up_to)
    prior=D/v/s;src=prior/'记录'
    old=(O/v/s).with_suffix('.json');r=read(old)
    lib=tool(v,mode);build=read(lib.parent/'build.json')
    assert build['binary']==sha(lib)
    prior_reverse=0
    if previous=='slice':
        # The original post-turn branch must be complete and unscored.
        registration=read(prior/'登记.json');receipt=read(src/'receipt.json')
        assert r['score'] is False and r['plan']==registration
        assert not registration['scored'] and not registration['from_tray']
        assert registration['program']==build and receipt['program']==build and not receipt['scored']
        assert receipt['registration']==r['inputs']==sha(prior/'登记.json')
        assert registration['case']==t and registration['parent']==v
        # A pre-existing reverse stroke is part of the stored controller
        # history. Verify it from the command ledger rather than assuming
        # every origin had the same acquisition path.
        prior_reverse=sum(r0['record']=='turn' and float(r0['command_deg'])<0
            for r0 in lines(p/'finish/trajectory.csv.policy') if int(r0['index'])<entry)
        assert registration['reverse']==prior_reverse and 'J35_BOUNDARY_IO' in (lib.parent/'slice.cpp').read_text()
        assert not r['release'] and not any(int(x['event'])>0 for x in r['alerts'])
        assert len(r['streams'])==6 and all(sha(src/k)==v0['sha'] for k,v0 in r['streams'].items())
        signals=registration['inputs']
    else:assert not r['scored']
    if previous=='dynamic':
        witness=read(prior/'登记.json')
        assert r['registration']==sha(prior/'登记.json') and w_match(r,src)
        instrument=D/v/'局部仪表'/mode
        assert read(instrument/'构建.json')['assembly']==build and sha(instrument/'transient.so')==witness['binary']
        assert not any(int(y['release'])for y in r['entry'])
        names=['input.json','harness.json','wire_contact.json','start/live.mjb','start/arm.mjb','start/carry.npz',
              'pickup/prefix.json','pickup/depth.npz','finish/request.json']
        if (p/'orbit.json').is_file():names.append('orbit.json')
        signals={k:sha(p/k)for k in names}
    elif previous!='slice':
        assert not r['open']and r['receipt']==sha(src/'receipt.json')
        assert read(src/'receipt.json')['registration']==sha(prior/'登记.json')
        assert r['entry']['program']==build
        signals=r['entry']['signals']
    # Only bounded, ungraded diagnostics can elect a short-lived RAM
    # ledger. The captures and all scored primary records remain on disk.
    safety(D,305 if buffer else 307)
    key=Path('接续试段')/mode/idname(t,grip+1,end)
    x=D/v/key;d=x/'记录';root=x/t
    if buffer:
        from 暂存短段 import scratch
        assert 0<end-grip<=35 and not x.exists()
        x.mkdir(parents=True)
        d=scratch(x)
    d.mkdir(parents=True)
    inputs={}
    for name,stamp in signals.items():
        if 'trajectory.csv.at_' in name:continue
        y=root/name;y.parent.mkdir(exist_ok=True,parents=True);y.symlink_to(p/name)
        assert sha(y)==stamp;inputs[name]=stamp
    for ext in ('','.ctrl'):
        a=src/('trace.csv.rest_'+str(grip+1)+ext)
        assert a.is_file()
        y=root/'finish'/('trajectory.csv.at_'+str(grip+1)+ext)
        y.symlink_to(a);inputs[y.relative_to(root).as_posix()]=sha(a)
    phase=lines(src/'trace.csv.forces')
    assert not any(z['record']=='turn'and float(z['command_deg'])<0. for z in lines(src/'trace.csv.policy')if int(z['index'])<=grip)
    assert int(phase[0]['index'])==entry and int(phase[-1]['index'])==up_to
    baseline=sum(int(z['steps'])for z in phase if 0<=int(z['index'])<=grip)
    assert baseline>0
    write(x/'登记.json',dict(scored=False,method=mode,source=sha(old),inputs=inputs,code=sha(Path(__file__)),trial=t,
         activation=grip+1,limit=end,earlier_reverse_count=prior_reverse,prefix=baseline,assembly=build,time=now()))
    os.environ.update(J35_LAST_SLICE=str(end),J35_SLICE=str(prior_reverse))
    print(mode,'recovery',grip+1,end,flush=True)
    call(cmodel(v),root,d,grip+1,lib)
    finish(v,x,d,key,src,baseline,buffer)
def finish(v,x,d,key,src,baseline,buffer):
    reg=read(x/'登记.json')
    assert not reg['scored'] and reg['prefix']==baseline and x==D/v/key
    assert read(d/'run.json')['warnings']==[]
    if buffer:assert d==Path(read(x/'暂存.json')['directory'])/'记录'
    first=raw(d/'trace.csv.guard',78)[0,0]
    orig=raw(src/'trace.csv.guard',78)
    packet=int(np.searchsorted(orig[:,0],first))
    streams={}
    for label,n,c in sources:
        k=baseline if c==1 else packet
        a=raw(src/label,n)[k:];b=raw(d/label,n)
        assert len(b)>=len(a)>0 and np.array_equal(a.view('u8'),b[:len(a)].view('u8')),label
        streams[label]=dict(prefix=len(a),total=len(b),sha=sha(d/label))
    h=raw(d/'thread.f64',18);b=raw(d/'2.f64',22);u=lines(d/'trace.csv.forces')
    assert len(b)==len(h)==sum(int(row['steps'])for row in u if int(row['index'])>=0)
    turns=blocks(d,source_version=v if buffer else None);alerts=lines(d/'trace.csv.events');votes=lines(d/'trace.csv.regrasp')
    held=bool(u[-1]['index']=='-1'and int(u[-1]['steps'])==23040 and any(int(row['release'])for row in votes) and
       (h[-23040:,9:11]>0).all()and (h[-23040:,13]==128).all()and not b[-23040:,[4,10,16,9,15,21]].any())
    output=x/'待封存.json' if buffer else (O/v/key).with_suffix('.json')
    write(output,dict(registration=sha(x/'登记.json'),review=sha(Path(__file__)),version=v,scored=False,streams=streams,turns=turns,
       alerts=alerts,votes=votes,peaks=b[:,[19,13,7]].max(0).tolist(),end_depth=h[-1,16],stop=h[-1,10],retained=held,
       result=read(d/'run.json')['decision']))
    print('matching',streams['2.f64']['prefix'],'last',h[-1,16],'seat',h[-1,10],'held',held,'alerts',len(alerts))
    for z in turns:print(z['index'],round(z['advance_mm'],6),round(z['relative_deg'],3),round(z['torque100_Nm'],4))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:5],*map(int,sys.argv[5:]))
