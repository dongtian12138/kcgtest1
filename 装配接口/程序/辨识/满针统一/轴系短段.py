"""A bounded pre-release trial. The archived state is taken at the interface
between search and mating. Input measurements are unchanged. The high-rate
observation and force evidence is separate from every scored start."""
from 进度 import *
from 试段 import call,tool
from 交接轴系 import compensate
from 续到撤手 import once
import inspect,tempfile,hashlib
from 封存 import reference_rows

def revised(code):
    insert=inspect.getsource(compensate)+'\n'
    code=once(code,'def steering_for(packet,source):',insert+'def steering_for(packet,source):')
    return once(code,"        tilt=tap['samples'][-1,6:8]",
                 """        # The servo starts a new frame at screw handoff.
        # Keep the existing steering API, which negates this argument.
        tilt=-compensate(tap['samples'][-1])""")

def work(v,t,variant,last):
    assert variant in {'axes','direct'} and t.startswith('C_')and t[2]in 'LH' and t[3:].isdigit() and 0<last<100
    label=Path('轴系短段')/variant/f'{t}_0_{last}'
    return D/v/label,(O/v/label).with_suffix('.json')

def steering(source,trial,variant):
    dest=trial/'finish'
    before=(source/'finish/cable_view.py').read_text()
    fn=before if variant=='direct'else revised(before)
    env=dict(__file__=str(source/'finish/cable_view.py'),__name__='cable_view_ungraded')
    exec(compile(fn,'<interface camera>','exec'),env)
    with np.load(dest/'cable_image.npz')as f:
        packet={k:f[k]for k in f.files}
    current=env['steering_for'](packet,trial/'start')
    prior=read(dest/'request.json')['corridor']
    out=np.asarray(current['parameters'])
    original=np.asarray(prior['parameters'])
    assert np.array_equal(out[:6],original[:6])and np.array_equal(out[8:],original[8:])
    assert {k:q for k,q in current.items()if k!='parameters'}=={k:q for k,q in prior.items()if k!='parameters'}
    with np.load(trial/'start/packets.npz')as f:entry=f['samples'][-1]
    assert np.array_equal(original[6:8],-entry[6:8])
    assert np.array_equal(out[6:8],-entry[6:8]if variant=='direct'else compensate(entry))
    return out,dict(steering=out.tolist(),original=original.tolist(),delivered=entry[:9].tolist(),
       control=hashlib.sha256(fn.encode()).hexdigest(),original_control=hashlib.sha256(before.encode()).hexdigest())

def launch(v,t,variant,last):
    prior='P76';q,g,o=paths(prior,t);m=cmodel(v)
    assert v=='P77'and (o/'登记.json').is_file()
    assert (o/'整程.json').exists() or (o/'求解中止.json').exists()
    program=spec(v);a=spec(prior)['assembly'];b=program['assembly']
    assert {s for s in set(a)|set(b)if a.get(s)!=b.get(s)}=={'finish/continuous.cpp','control/load_guard.hpp','finish/overlap.o'}
    top,report=work(v,t,variant,last)
    assert not top.exists() and not report.exists()
    assert read(q/'finish/request.json')['sub']==4
    assert read(q/'input.json')['source']==a or all(sha(cmodel(prior)/k)==s for k,s in read(q/'input.json')['source'].items())
    sys.path[:0]=[str(m/'finish'),str(m)]
    params,method=steering(m,q,variant)
    assert method['original_control']==b['finish/cable_view.py']
    lib=tool(v,'exact')
    assert read(lib.parent/'build.json')['program']==b['finish/continuous.cpp']
    ram=Path('/dev/shm')
    safety(D,304.5)
    if shutil.disk_usage(ram).free<3*2**30:raise MemoryError('insufficient buffer')
    if int(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])<11*2**20:raise MemoryError('reserve for desktop')
    keys=['input.json','start/live.mjb','start/arm.mjb','start/carry.npz','start/packets.npz','pickup/prefix.json',
          'finish/cable_image.npz','finish/request.json','harness.json','wire_contact.json','pickup/depth.npz']
    if (q/'orbit.json').exists():keys.append('orbit.json')
    inputs={k:sha(q/k)for k in keys}
    record=dict(program=program['root'],prototype=read(lib.parent/'build.json'),model=prior,
        inputs=inputs,policy=method,source=sha(Path(__file__)),parent=sha(o/'登记.json'),
        base=sha(HERE/'试段.py'),trial=t,v=v,variant=variant,start=0,last=last,scored=False,from_tray=False,
        time=now())
    top.mkdir(parents=True)
    write(top/'登记.json',record)
    data=Path(tempfile.mkdtemp(prefix='axis-j599-',dir=ram))
    write(top/'暂存.json',dict(dir=str(data)))
    external=inspect.getsource(call)
    external=once(external,"    local=dict(__file__=str(src),__name__='pilot',m_path=m)",
      """    obs=once(obs,"steering=np.ascontiguousarray(req['corridor']['parameters'],dtype=np.float64)",
             'steering=np.ascontiguousarray(delivered,dtype=np.float64)')
    local=dict(__file__=str(src),__name__='pilot',m_path=m,delivered=delivered)""")
    scope=dict(call.__globals__,delivered=params)
    exec(compile(external,'<bounded from handoff>','exec'),scope)
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE='0')
    print(v,t,variant,last,'orientation deg',np.degrees(params[6:8]),'entered',flush=True)
    scope['call'](m,q,data,0,lib)
    assert all(sha(q/k)==s for k,s in inputs.items())
    print(read(data/'run.json')['decision'],flush=True)

def buffer(top):
    here=Path(read(top/'暂存.json')['dir'])
    assert here.parent==Path('/dev/shm') and here.name.startswith('axis-j599-') and here.resolve()==here
    assert here.stat().st_uid==os.getuid() and here.stat().st_mode&0o077==0
    return here

def compare(v,t,variant,last):
    top,report=work(v,t,variant,last)
    prior='P76';p,g,o=paths(prior,t);stamp=read(top/'登记.json')
    assert not stamp['scored']and not stamp['from_tray']
    assert all(sha(p/k)==h for k,h in stamp['inputs'].items())
    d=buffer(top);out=read(d/'run.json');fs=lines(d/'trace.csv.forces')
    a=raw(d/'2.f64',22);b=raw(d/'thread.f64',18);z=raw(d/'trace.csv.guard',78)
    assert len(a)==len(b) and not out['warnings'] and len(z)<=len(a)//32+1
    assert np.isfinite(a).all()and np.isfinite(b).all()
    pairs=[('2.f64','',22),('thread.f64','m2_steps.f64',18),('trace.csv.guard','trajectory.csv.guard',78),
       ('trace.csv.sensing','trajectory.csv.sensing',14),('trace.csv.poses','trajectory.csv.poses',31),('trace.csv.mesh','trajectory.csv.mesh',4)]
    signals={}
    for key,filename,w in pairs:
        x=raw(d/key,w)
        base=p/'finish'/filename if filename else g/key
        y=reference_rows(prior,t,base,w,0,len(x))
        h=min(len(x),len(y));idx=np.flatnonzero((x[:h].view('u8')!=y[:h].view('u8')).any(1))
        prefix=int(idx[0]) if len(idx)>0 else h
        signals[key]=dict(sha=sha(d/key),available=h,rows=len(x),equal_prefix=prefix)
    steps=0;segments=[]
    for r in fs:
        j=int(r['index'])
        if j<0:continue
        n=int(r['steps'])
        if not n:continue
        y=a[steps:steps+n];h=b[steps:steps+n]
        assert len(y)==n
        motion=dict(j=j,mode=int(r['act']),steps=n,begin=steps,end=steps+n,
                 peak_N=y[:,[19,13,7]].max(0).tolist(),begin_mm=float(h[0,16]),end_mm=float(h[-1,16]),
                 turn_deg=float(np.degrees(float(r['spin1'])-float(r['spin0']))),
                 tooth_peak_N=float(h[:,9].max()),min_gap_mm=float(h[:,17].min()),seat_max_N=float(h[:,10].max()))
        segments.append(motion);steps+=n
    assert steps<=len(a) and segments[0]['j']==0
    record=dict(launch=sha(top/'登记.json'),reader=sha(HERE/'轴系短段.py'),case=t,v=v,variant=variant,
       policy=stamp['policy'],program=stamp['program'],start_state=stamp['inputs']['start/carry.npz'],from_tray=False,
       scored=False,end_requested=last,last_complete=segments[-1]['j'],reason=out['decision'],samples=len(a),
       steps_without_completed_action=len(a)-steps,guard=lines(d/'trace.csv.events'),fixture_steps=int(np.any(a[:,[21,15,9]]>0.,axis=1).sum()),
       initial_same_steps=signals,peak_N=a[:,[19,13,7]].max(0).tolist(),end_depth_mm=float(b[-1,16]),
       tooth_peak_N=float(b[:,9].max()),min_gap_mm=float(b[:,17].min()),actions=segments)
    write(report,record)
    print(t,variant,record['reason'],len(a),record['last_complete'],'peak',np.round(record['peak_N'],3),'end',round(record['end_depth_mm'],5),
          'guard',len(record['guard']),'fixture',record['fixture_steps'],'prefix',[row['equal_prefix']for row in signals.values()])
    for r in segments:
        if r['mode']==6:print('turn',r['j'],round(r['turn_deg'],2),'deg advance',round(r['end_mm']-r['begin_mm'],4),'mm peak',round(max(r['peak_N']),2))
if __name__=='__main__':
    assert __debug__
    op,v,t,variant,last=sys.argv[1:];assert op in ('launch','compare')
    globals()[op](v,t,variant,int(last))
