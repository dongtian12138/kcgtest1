"""Isolate a shorter branch within a bounded diagnostic. Keep the actual
checkpoint and all loads in the source, hard-disable trial grading."""
from 试段 import *
from 起扣复现 import pilot as closed_rows
def from_probe(v,t,parent,start,last,j,end,mode):
    u,g,out=paths(v,t)
    point,origin,_=points(v,t,start,last,parent)
    earlier=list((D/v/'跨抓'/parent).glob(f'{t}_{start}_*_{last}'))
    if '+'in parent:
        # An independent regrasp has its own saved history and a signed-in
        # initial record. Accept only a fully registered, ungraded ancestor.
        a,b=parent.rsplit('+',1);assert all(z.isidentifier()for z in a.split('+'))and b.isidentifier()
        point=D/v/'同抓'/a/b/idname(t,start,last);origin=point/'记录'
        stub=read(point/'登记.json');receipt=read(origin/'receipt.json')
        summary=read((O/point.relative_to(D)).with_suffix('.json'))
        assert not receipt['scored'] and not stub['scored'] and not summary['scored']
        assert summary['receipt']==sha(origin/'receipt.json') and summary['entry']==stub
        assert receipt['registration']==sha(point/'登记.json') and receipt['lib']==stub['program']['binary']
        assert stub['version']==v and stub['case']==t and stub['source_mode']==a and stub['candidate']==b
        assert stub['start']==start and stub['last']==last and start<j<=last
        assert summary['steps']==len(closed_rows(v,origin/'2.f64',22))
        shared=dict(parent=v,case=t,scored=False,reverse=None,inputs={k:key for k,key in stub['signals'].items() if 'trajectory.csv.'not in k})
    elif not point.exists() and earlier:
        # A verified in-grasp branch. The first action was shortened from
        # the front, never stitched into a grade. Only the later independent
        # activation point is eligible for another bounded experiment.
        point,=earlier
        origin=point/'记录'
        stub=read(point/'登记.json')
        assert not stub['scored'] and stub['t']==t and stub['method']==parent and start<j
        assert stub['v']==v and stub['action']==start and stub['end']==last
        receipt=read((O/point.relative_to(D)).with_suffix('.json'))
        assert not receipt['scored'] and receipt['registration']==sha(point/'登记.json')
        assert receipt['source']==stub['source']
        assert hashlib.sha256(memoryview(closed_rows(v,origin/'2.f64',22))).hexdigest()==receipt['channels']['2.f64']['sha']
        names=['input.json','start/live.mjb','start/arm.mjb','start/carry.npz','harness.json',
            'wire_contact.json','pickup/prefix.json','pickup/depth.npz','finish/request.json']
        if (u/'orbit.json').exists():names.append('orbit.json')
        shared=dict(parent=v,case=t,scored=False,reverse=None,inputs={k:sha(u/k) for k in names})
    elif not point.exists() and (D/v/'接续试段'/parent/idname(t,start,last)).is_dir():
        # Only a closed extension with its two-sided overlap receipt
        # may be used as a source. It remains outside the scored group.
        point=D/v/'接续试段'/parent/idname(t,start,last);origin=point/'记录'
        stub=read(point/'登记.json');stamp=(O/point.relative_to(D)).with_suffix('.json')
        assert not stub['scored']and stub['method']==parent
        assert stub['trial']==t and stub['activation']==start and stub['limit']==last and start<j<=last
        assert stub['assembly']['mode']==parent
        if stamp.is_file():
            report=read(stamp)
            assert not report['scored'] and not read(origin/'run.json')['warnings']
            assert report['registration']==sha(point/'登记.json') and report['version']==v
            assert len(report['streams'])==6
            for key,width in [('2.f64',22),('trace.csv.guard',78)]:
                data=closed_rows(v,origin/key,width)
                assert 0<report['streams'][key]['prefix']<=len(data)==report['streams'][key]['total']
                assert hashlib.sha256(memoryview(data)).hexdigest()==report['streams'][key]['sha']
        else:
            # The parent may continue beyond a CLOSED earlier observation.
            # Require its immutable before-state, exact overlap and an
            # already completed comparison window, with a later row.
            from 临界复算 import sources
            assert end<last and not (origin/'run.json').exists()
            stem=idname(t,start-1,start+4)+'.json'
            choices=[O/v/'试段'/parent/stem]+list((O/v/'同抓').glob('*/'+parent+'/'+stem))
            first,=[f for f in choices if f.is_file()and sha(f)==stub['source']]
            entry=read(first);oldroot=D/first.relative_to(O).with_suffix('')/'记录'
            rec=read(oldroot/'receipt.json')
            assert rec['registration']==sha(oldroot.parent/'登记.json')and not rec['scored']
            assert not read(oldroot/'run.json')['warnings']
            if 'plan' in entry:
                assert not entry['score'] and entry['inputs']==rec['registration']
                assert stub['assembly']==entry['plan']['program']
            else:
                assert not entry['scored'] and entry['entry']==read(oldroot.parent/'登记.json')
                assert stub['assembly']==entry['entry']['program']and entry['receipt']==sha(oldroot/'receipt.json')
            assert sha(D/v/'短测库'/parent/'slice.so')==stub['assembly']['binary']
            act=lines(origin/'trace.csv.forces')
            assert max(int(rr['index'])for rr in act)>end
            n=sum(int(rr['steps'])for rr in act if start<=int(rr['index'])<=end)
            assert n>0 and not any(int(r['release'])for r in lines(origin/'trace.csv.regrasp')if int(r['open'])<=end)
            for key,width,hop in sources:
                a=closed_rows(v,oldroot/key,width)
                if 'streams'in entry:
                    assert hashlib.sha256(a).hexdigest()==entry['streams'][key]['sha']
                elif hop==1:assert len(a)==entry['steps']
                y=raw(origin/key,width)
                i=stub['prefix']if hop==1 else int(np.searchsorted(a[:,0],y[0,0]))
                assert len(y)>=n//hop>len(a)-i>0
                assert np.array_equal(a[i:].view('u8'),y[:len(a)-i].view('u8'))
        shared=dict(parent=v,case=t,scored=False,reverse=None,inputs=stub['inputs'])
    elif not point.exists():
        # The continuation replays a hold, exactly one slot after its
        # original pilot began. Use only that earlier registration.
        point=D/v/'后继'/parent/idname(t,start,last)
        origin=point/'记录';stub=read(point/'登记.json')
        assert not stub['grade'] and stub['t']==t and stub['method']==parent
        doc=O/v/'试段'/parent/(idname(t,start-1,start+4)+'.json')
        assert sha(doc)==stub['previous']
        shared=read(doc)['plan']
        assert shared['program']==stub['profile']
        shared=dict(shared,inputs=stub['inputs'])
    else:
        shared=read(point/'登记.json')
    assert shared['parent']==v and shared['case']==t and not shared['scored']
    assert start<=j<=last and j<=end
    f=origin/f'trace.csv.at_{j}'
    if not f.is_file()and (origin/f'trace.csv.rest_{j}').is_file():
        row=read(u/'finish/request.json')['actions']
        assert j>0 and row[j][0]==0 and row[j-1][0]==6
        f=origin/f'trace.csv.rest_{j}'
        assert Path(str(f)+'.ctrl').is_file()
    if not f.is_file()and (origin/f'trace.csv.recover_{j}').is_file():
        assert read(u/'finish/request.json')['actions'][j][0]==12
        f=origin/f'trace.csv.recover_{j}'
        assert Path(str(f)+'.ctrl').is_file()
    assert f.is_file()and f.stat().st_size>8192
    r=lines(origin/'trace.csv.forces')
    turns=lines(origin/'trace.csv.policy')
    assert max(int(x['index'])for x in r)>=j-1
    begin=sum(int(a['steps'])for a in r if 0<=int(a['index'])<j)
    # Nested rollouts may begin after a reversal that is absent
    # from the immediate parent's trace. Read all preceding commands
    # in this exact station, then check the overlapping local record.
    from 回退历史 import history
    prior=history(f,read(u/'finish/request.json')['actions'],j,turns,shared['reverse'])
    work=D/v/'同抓'/parent/mode/idname(t,j,end)
    k=O/v/'同抓'/parent/mode/(idname(t,j,end)+'.json')
    return work,k,shared,begin,prior,f,origin
def launch2(v,t,parent,start,last,j,end,mode):
    p,g,_=paths(v,t)
    x,ev,r,begin,prior,f,src=from_probe(v,t,parent,start,last,j,end,mode)
    root=x/t;d=x/'记录';m=cmodel(v)
    assert not d.exists()
    # A regrasp and its post-turn readback fit in the single-grip
    # storage envelope, including the possible 3 s unladen tail.
    safety(D,307 if end-j<=20 else 309)
    lib=tool(v,mode)
    y={}
    for k,z in r['inputs'].items():
        if 'trajectory.csv.at_'in k or 'trajectory.csv.seal_'in k:continue
        h=root/k;h.parent.mkdir(parents=True,exist_ok=True)
        if not h.exists():h.symlink_to(p/k)
        assert sha(h)==z
        y[k]=z
    h=root/'finish'/f'trajectory.csv.at_{j}'
    if not h.exists():h.symlink_to(f)
    assert sha(h)==sha(f)
    y['finish/'+h.name]=sha(h)
    if '.recover_'in f.name or '.rest_'in f.name:
        assert 'J35_BOUNDARY_IO'in (lib.parent/'slice.cpp').read_text()
        ext=Path(str(f)+'.ctrl');dest=Path(str(h)+'.ctrl')
        if not dest.exists():dest.symlink_to(ext)
        y['finish/'+dest.name]=sha(ext)
        assert sha(dest)==sha(ext)
    doc=dict(version=v,case=t,source_mode=parent,locked=sha(src.parent/'登记.json'),start=j,at=begin,
       last=end,candidate=mode,reversed_before=prior,program=read(lib.parent/'build.json'),scored=False,time=now(),signals=y,code=sha(Path(__file__)))
    write(x/'登记.json',doc)
    d.mkdir()
    os.environ.update(J35_LAST_SLICE=str(end),J35_SLICE=str(prior))
    print(mode,'from',parent,t,j,end,'unscored',flush=True)
    call(m,root,d,j,lib)
    write(d/'receipt.json',dict(scored=False,registration=sha(x/'登记.json'),source=sha(f),lib=sha(lib)))
    compare(v,t,parent,start,last,j,end,mode)
def compare(v,t,parent,start,last,j,end,mode):
    x,ev,r,begin,prior,f,origin=from_probe(v,t,parent,start,last,j,end,mode)
    event=read(x/'登记.json');assert event['signals'][f'finish/trajectory.csv.at_{j}']==sha(f)
    d=x/'记录';a=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    assert len(a)==len(h)
    b=closed_rows(v,origin/'2.f64',22)[begin:]
    assert len(a)and len(b)and np.array_equal(a[0],b[0])
    w=raw(d/'trace.csv.guard',78)
    old=closed_rows(v,origin/'trace.csv.guard',78);offset=int(np.searchsorted(old[:,0],w[0,0]));old=old[offset:]
    common=min(len(a),len(b));diff=np.flatnonzero((a[:common].view('u8')!=b[:common].view('u8')).any(1))
    initial=int(diff[0])if len(diff)else common
    n=min(len(w),len(old));dif=np.flatnonzero((w[:n].view('u8')!=old[:n].view('u8')).any(1))
    clean=int(dif[0])if len(dif)else n
    if mode==parent:
        if end<=last:
            assert initial==len(a) and clean==len(w)
        else:
            # Same-policy continuations must match the *entire* remainder
            # of their predecessor and cross the previous boundary.
            assert len(a)>len(b)==initial and len(w)>len(old)==clean
            from 临界复算 import sources
            for name,width,div in sources:
                xref=closed_rows(v,origin/name,width)
                add=raw(d/name,width)
                cut=begin if div==1 else int(np.searchsorted(xref[:,0],add[0,0]))
                assert len(add)>len(xref)-cut>0
                assert np.array_equal(xref[cut:].view('u8'),add[:len(xref)-cut].view('u8'))

    r=lines(d/'trace.csv.forces')
    assert sum(int(y['steps'])for y in r if int(y['index'])>=0)==len(a)
    a0=a[:,[19,13,7]]
    alerts=lines(d/'trace.csv.events');votes=lines(d/'trace.csv.regrasp')
    eligible=any(int(x['release'])for x in votes)
    stop=bool(eligible and r[-1]['index']=='-1' and (h[-23040:,13]==128).all()and (h[-23040:,9:11]>0.).all()
           and not a[-23040:,[16,10,4,9,15,21]].any() and (h[-23040:,14]>0.).all())
    from 受力全窗 import worst
    y=blocks(d)
    out=dict(entry=event,receipt=sha(d/'receipt.json'),steps=len(a),prefix=initial,matched_packets=clean,scored=False,
        depth=float(h[-1,16]),stop_N=float(h[-1,10]),contact=int(h[-1,13]),held3=stop,open=eligible,alerts=alerts,grips=y,
        peak=a0.max(0).tolist(),mean100=[worst(q,100)[0]for q in a0.T],fixture=int((a[:,[21,15,9]]>0).any(1).sum()),
        result=read(d/'run.json')['decision'],transfer=lines(d/'trace.csv.qualification'))
    write(ev,out)
    print(mode,j,end,initial,len(a),round(out['depth'],6),round(out['stop_N'],2),eligible,stop,len(alerts),np.round(out['peak'],2),np.round(out['mean100'],2))
    for m in y[-6:]:print(m['index'],round(m['advance_mm'],5),round(m['relative_deg'],3),round(m['torque100_Nm'],3),round(sum(m['normal']),3))
if __name__=='__main__':
    assert __debug__;method,v,t,parent=sys.argv[1:5]
    globals()[method](v,t,parent,*map(int,sys.argv[5:9]),sys.argv[9])
