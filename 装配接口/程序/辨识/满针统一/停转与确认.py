"""Compare wrist control on the exact same post-alignment contact state.
Use the two registered measurement channels, model, cable and guard.
The bounded driver cannot assign release credit to the full run."""
from 轴系接触复读 import *
from 临界复算 import sources
from 试段 import control

def branch(t,mode,entry,end):
    rel=Path('停转对照')/mode/f'{t}_{entry}_{end}'
    return D/'P78'/rel,(O/'P78'/rel).with_suffix('.json')

def launch(t,mode,entry,end,early,late):
    v='P78'
    src,old=loc(t,early,late);prev=read(old)
    reg=read(src/'登记.json');p,g,o=paths(reg['base'],t)
    assert prev['prototype']==sha(src/'登记.json')and not reg['scored'] and reg['trial']==t
    assert entry>prev['first_change']['j'] and prev['first_change']['positive_grip_steps']==0
    assert entry<=end<=entry+35
    assert spec(v)['assembly']['finish/cable_view.py']==reg['policy']['control']
    assert all(sha(p/name)==h for name,h in reg['inputs'].items())
    orig=buffer(src);stamp=orig/f'trace.csv.at_{entry}'
    assert stamp.stat().st_size>8192
    first=[r for r in prev['stage']if r['j']==entry][0];assert first['mode']==6
    assert not any(r['record']=='turn'and float(r['command_deg'])<0. for r in lines(orig/'trace.csv.policy')if int(r['index'])<entry)
    top,target=branch(t,mode,entry,end)
    assert not top.exists()and not target.exists()
    safety(D,304.5)
    ram=Path('/dev/shm');assert shutil.disk_usage(ram).free>4*2**30
    assert int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])>11*2**20
    lib=directly_bounded(v,mode);meta=read(lib.parent/'build.json')
    assert meta['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert 'isolated_contact'not in meta
    inp=top/'输入';inp.mkdir(parents=True)
    for fn,digest in reg['inputs'].items():
        if 'trajectory.csv.at_'in fn or fn=='finish/request.json':continue
        y=inp/fn;y.parent.mkdir(parents=True,exist_ok=True);y.symlink_to(p/fn)
        assert sha(y)==digest
    shutil.copy2(stamp,inp/f'finish/trajectory.csv.at_{entry}')
    q=read(p/'finish/request.json')
    assert q['corridor']['parameters']==reg['policy']['original']
    q['corridor']['parameters']=reg['policy']['steering']
    write(inp/'finish/request.json',q)
    inputs={f.relative_to(inp).as_posix():sha(f)for f in inp.rglob('*')if f.is_file()}
    activation=dict(v=v,trial=t,early=early,late=late,entry=entry,end=end,offset=first['begin'],step=reg['pre_steps']+first['begin'],
       variant=mode,prototype=meta,scored=False,from_tray=False,input=inputs,prior=sha(old),state=sha(stamp),
       source=sha(Path(__file__)),time=now())
    write(top/'登记.json',activation)
    data=Path(tempfile.mkdtemp(prefix='axis-j599-',dir=ram));write(top/'暂存.json',dict(dir=str(data)))
    os.environ.update(J35_LAST_SLICE=str(end),J35_SLICE=str(reg['reverse']))
    print('start',t,entry,end,mode,flush=True)
    call(cmodel(v),inp,data,entry,lib)
    assert all(sha(inp/k)==a for k,a in inputs.items())
    print(read(data/'run.json')['decision'],flush=True)

def compare(t,mode,entry,end,early,late):
    v='P78';top,report=branch(t,mode,entry,end);b=buffer(top)
    source,old=loc(t,early,late);a=buffer(source)
    y=read(top/'登记.json');prior=read(old)
    assert not y['scored'] and y['prior']==sha(old) and not prior['scored']
    assert y['state']==sha(a/f'trace.csv.at_{entry}')and y['prototype']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    out=read(b/'run.json');assert not out['warnings']
    rows=[r for r in lines(b/'trace.csv.forces')if int(r['index'])>=0 and int(r['steps'])>0]
    assert int(rows[0]['index'])==entry
    guard=raw(b/'trace.csv.guard',78)
    offset=int(np.searchsorted(raw(a/'trace.csv.guard',78)[:,0],guard[0,0]))
    check={}
    for key,w,hop in sources:
        assert sha(a/key)==prior['signals'][key]['sha']
        base=raw(a/key,w)[y['offset'] if hop==1 else offset:];new=raw(b/key,w)
        common=int(diff(base,new))
        assert common>0
        check[key]=dict(start_step=y['step'],equal=common,prior=len(base),rows=len(new),sha=sha(b/key))
        if mode=='exact':assert common==min(len(base),len(new))
    pose=raw(b/'trace.csv.poses',31);f=raw(b/'2.f64',22);z=raw(b/'thread.f64',18)
    cut=np.cumsum([int(r['steps'])for r in rows])
    assert len(f)==len(pose)==len(z) and len(z)>=cut[-1]
    forces=f[:,[19,13,7]];av=np.cumsum(np.vstack([np.zeros(3),forces]),axis=0)
    taps=lines(b/'trace.csv.events');voting=lines(b/'trace.csv.regrasp')
    permits=[q for q in voting if int(q['release'])]
    held=bool(permits and lines(b/'trace.csv.forces')[-1]['index']=='-1'and
             (z[-23040:,9:11]>0).all()and (z[-23040:,13]==128).all()and (z[-23040:,14]>0).all()and
             not f[-23040:,[16,10,4,21,15,9]].any() and len(z)==cut[-1])
    steps=[];i=0
    for r,k in zip(rows,cut):
        j=int(r['index'])
        steps.append(dict(j=j,mode=int(r['act']),steps=int(k-i),min_mm=float(r['min_depth']),end_mm=float(r['depth1']),
           advance_mm=float(r['depth1'])-float(r['depth0']),motion_deg=float(np.degrees(float(r['spin1'])-float(r['spin0']))),
           peak_N=forces[i:k].max(0).tolist(),stop_peak_N=float(z[i:k,10].max())))
        i=int(k)
    result=dict(v=v,t=t,variant=mode,scored=False,prototype=sha(top/'登记.json'),review=sha(Path(__file__)),start=y,
        signals=check,motion=steps,total=len(z),events=taps,votes=voting,acceptance=lines(b/'trace.csv.qualification'),
        peak_N=forces.max(0).tolist(),peak100_N=((av[768:]-av[:-768])/768).max(0).tolist(),result=out['decision'],
        end_depth_mm=float(z[-1,16]),end_shoulder_N=float(z[-1,10]),retained3=held,minimum_shoulder_3s_N=float(z[-23040:,10].min())if held else None,
        flange_samples=int(np.any(f[:,[21,15,9]]>0,axis=1).sum()))
    print(mode,t,len(z),check['2.f64']['equal'],[r['index']for r in taps],np.round(result['peak_N'],3),held,result['end_shoulder_N'],flush=True)
    for q in result['acceptance']:print(q['turn'],q['condition'],q['beyond_detent'],q['above_work'],q['current'],q['approach_peak_Nm'],q['required_Nm'],flush=True)
    if len(z)==cut[-1]:result['geometry']=shell(v,t,b,pose,cut)
    write(report,json.loads(json.dumps(result,allow_nan=False,default=lambda p:p.item())))
if __name__=='__main__':
    assert __debug__
    op,t,mode=sys.argv[1:4];args=[t,mode,*map(int,sys.argv[4:])]
    if op in ('launch','compare'):globals()[op](*args)
    else:
        from 轴系短段留存 import store
        store(*branch(*args[:4]),op)
