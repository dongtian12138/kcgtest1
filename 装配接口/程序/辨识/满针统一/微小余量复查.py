"""Off-line supplemental measurement. Never rewrite path.npz,
clearance.json, result.json, any official grade or a trajectory.
Use the original CAD surfaces & FCL check, refining small positive bounds on
link pairs after the original grouping tolerance was subtracted.
Every single stored input pose is supplied. The check itself skips
distance queries only with a local displacement-based lower bound.
"""
from 进度 import *
def audit(v,t):
    p,m,o=paths(v,t);src=cmodel(v)
    sys.path[:0]=[str(src/'finish'),str(src)]
    from path import collect
    from clear import transforms,check_shell,roster
    cfg=read(p/'pickup/parameters.json');f=read(p/'clearance.json');grade=read(p/'result.json')
    index=read(p/'manifest.json');base=sha(p/'manifest.json')
    assert base==read(o/'实际装载.json')['manifest'] and sha(p/'result.json')==read(o/'整程.json')['record']
    for key in ['path.npz','clearance.json','finish/trajectory.csv.poses','start/poses.npy']:
        assert sha(p/key)==index[key]
    # Additional geometric audit on a separate copy of the check.
    # Include every clearance no greater than its own grouping debit.
    # A small positive grouped bound is NOT a failed collision check.
    flagged=[k for k,u in f['fixture'].items() if u['all_steps_lower_mm']<=u['sample_slack_mm']]
    assert flagged
    assert grade['checks']['sampled_geometry_clear'] and f['min_gap_mm']>0.
    links=sorted(set(roster.index(k.split('_',1)[1])for k in flagged))
    a,names,ends=collect(p)
    with np.load(p/'path.npz')as y:
        assert np.array_equal(a[y['rows']],y['poses']) and np.array_equal(ends,y['ends'])
        assert list(y['labels'])==names and len(y['poses'])==f['anchors']
    print('verified',len(a),links,flagged,flush=True)
    # Close each segment at a native action boundary. Retain exact
    # dense poses at every candidate in the handoff and release.
    def serial(x):
        # Convert all numpy stage indices and scalar measurements at
        # the point of creation. Reject non-numeric or nonfinite content.
        return json.loads(json.dumps(x,allow_nan=False,default=lambda z:z.item()))
    running=0;chunks=[]
    root=D/v/'微小余量复查'/t
    root.mkdir(parents=True,exist_ok=True)
    assert 'int' in str(ends.dtype)
    milestones=set(int(ends[n]) for n,name in enumerate(names) if name.startswith('s') and name[1:].isdigit()and int(name[1:])>=175)
    for end in sorted(milestones|{len(a)}):
        for lo in range(running,end,40000):
            hi=min(end,lo+40000)
            saved=root/f'{lo:08}-{hi:08}.json'
            if saved.is_file():
                data=read(saved)
                assert (data['manifest'],data['reader'])==(base,sha(Path(__file__)))
                chunks.append(data['row'])
                continue
            raw=a[lo:hi];T=transforms(raw)
            info=check_shell(T,cfg,raw[:,0],links,resolution=.005)
            out=dict(start=lo,end=hi,first_s=raw[0,0],last_s=raw[-1,0],
              start_phase=names[np.searchsorted(ends,lo,side='right')],end_phase=names[np.searchsorted(ends,hi-1,side='right')],info=info)
            out=serial(out);write(saved,dict(manifest=base,reader=sha(Path(__file__)),row=out))
            chunks.append(out)
            if len(chunks)%10==0:print('covered',hi,flush=True)
            if min(q['lower_mm'] for q in info.values())<.5:print('near',lo,hi,out['end_phase'],[(k,round(info[k]['lower_mm'],6))for k in flagged],flush=True)
            del T
        running=end
    assert chunks[-1]['end']==len(a)and sum(x['end']-x['start']for x in chunks)==len(a)
    result={}
    for name in flagged:
        allrows=[x['info'][name]for x in chunks]
        best=min((x for x in allrows if x['upper_mm'] is not None),key=lambda z:z['upper_mm'])
        result[name]=dict(before=f['fixture'][name],lower_mm=min(x['lower_mm'] for x in allrows),
                         upper_mm=best['upper_mm'],time_s=best['t'],calls=sum(x['calls']for x in allrows),
                         collisions=sum(x['hits']for x in allrows))
    assert base==sha(p/'manifest.json') and sha(p/'clearance.json')==index['clearance.json']
    lower=min([x['lower_mm'] for x in result.values()]+[x['all_steps_lower_mm']for k,x in f['fixture'].items() if k not in result])
    doc=dict(version=v,t=t,reference=sha(o/'整程.json'),native_grade=grade['outcome'],official=False,
        reader=sha(Path(__file__)),checker=sha(src/'finish/clear.py'),input=base,script=sha(src/'finish/path.py'),
        trajectory=index['finish/trajectory.csv.poses'],native_anchors=f['anchors'],all_physics_poses=len(a),
        original_lower_mm=f['min_gap_mm'],original_hits=sum(r['hits']for r in f['fixture'].values()),
        displacement_after_dense_selection_mm=0.,all_links_lower_mm=lower,
        separately_refined=result,chunks=chunks,grade_unchanged=True)
    write(o/'微小余量复查.json',serial(doc))
    print('original',f['min_gap_mm'],'additional lower',lower,'grade kept',grade['outcome'])
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
