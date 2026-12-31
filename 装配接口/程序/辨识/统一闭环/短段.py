"""Same-start laboratory for the five-case ground controller. This is
instrumentation for unscored slices only. No case ID is exposed to the
controller. Restore the pre-turn history omitted by V10 Station from the
past decisions, verify the physical prefix, never restore a future state."""
from 支点 import *
import ctypes,subprocess as sp,datetime,fcntl,math,numpy as np
from 续到撤手 import once,run
from 指令与驱动 import raw
from 同握验算 import digest,window
CPP='finish/continuous.cpp'
PAD='control/load_guard.hpp'
def metadata(p,j):
    def before(ext,k):
        a=table(p/'finish'/('trajectory.csv.'+ext));return [b for b in a if int(b[k])<j]
    gaps=before('gap','open');votes=before('regrasp','open');qual=before('qualification','turn');support=before('shoulder','measure')
    policy=[a for a in before('policy','index')if a['record']=='turn']
    assert len(gaps)==len(votes)==len(qual)
    prev=votes[-1]if votes else None
    assert not any(b['release']=='1'for b in votes)
    assert not prev or int(prev['turn'])==j-15
    if qual:assert qual[-1]['retry']==qual[-1]['stop']=='0'
    assert not any(a['event']!='0'for a in before('events','index'))
    old=bool(prev and prev['original']=='1'and prev['repeat']=='0'and prev['views']!='0')
    shoulder={int(a['measure'])+3 for a in support}
    work=bool(prev and int(prev['turn'])in shoulder and prev['valid']==prev['balanced']==prev['work']=='1'and prev['ambiguous']==prev['original']=='0'and prev['views']!='0'and gaps[-1]['reacquire']=='0')
    rev=sum(float(r['command_deg'])<0 for r in policy)
    return dict(verify=old,prior_work=work,reset=any(g['reacquire']=='1'for g in gaps),
        support=bool(qual and qual[-1]['request_support']=='1'),reverse=rev)
def inject(s):
    if '    // One continuous, sensed maneuver per grasp.'in s:
        marker='    for(int j=at;j<count;j++){'
        return once(s,marker,'''    if(!std::getenv("J35_SLICE"))throw std::runtime_error("pilot only");
    const int flags=std::atoi(std::getenv("J35_SLICE"));
    reversed_sectors=flags/16;reverse_done=reversed_sectors>0;
    const int last_slice=std::atoi(std::getenv("J35_LAST_SLICE"));
    for(int j=at;j<count;j++){
        if(j>last_slice && !release.passed)return;
''')
    a='    std::vector<double> scheduled;'
    s=once(s,a,a+'''
    if(at>0){
        // Only previously recorded online decisions are used here.
        if(!std::getenv("J35_SLICE"))throw std::runtime_error("pilot only");
        const int flags=std::atoi(std::getenv("J35_SLICE"));
        gap_deferred=flags&1;
        next_supported_test=flags&2;
        reversed_sectors=flags/16;reverse_done=reversed_sectors>0;
        previous_work=(flags&4)?at-15:-1;
        if(flags&8){
            if(shoulder!=at)throw std::runtime_error("unqualified verification checkpoint");
            verification=at;scheduled.assign(table,table+count*COL);
            double* v=scheduled.data()+at*COL;
            constexpr double span=12.+5.5;
            v[1]*=std::sqrt(span/v[2]);v[2]=span;
            table=scheduled.data();
        }
    }
    const int last_slice=std::atoi(std::getenv("J35_LAST_SLICE"));
''')
    a='    for(int j=at;j<count;j++){'
    return once(s,a,a+'''
        if(j>last_slice)return; // comparison horizon, no full-run score
''')
def make(U,name,patch):
    origin=U/'V10/新策略/联试整程/A/模型'
    path=U/'统一闭环/实验'/name;m=path/'模型'
    base=read(origin.parent/'build.json')
    assert set(patch)<={CPP,PAD,'finish/光学接口.py','control/rim.hpp'}
    assert set(patch)<=set(base['source'])
    proposal={k:hashlib.sha256(data.encode()).hexdigest()for k,data in patch.items()}
    source={**patch,CPP:inject(patch[CPP])}
    for k,data in source.items():base['source'][k]=base['changes'][k]=hashlib.sha256(data.encode()).hexdigest()
    path.mkdir(exist_ok=True,parents=True)
    with (path/'lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not m.exists():
            shutil.copytree(origin,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc','*.log'))
            (m/'bin').mkdir()
            for b in (origin/'bin').glob('*.bvh'):(m/'bin'/b.name).symlink_to(b)
            for k,data in source.items():(m/k).write_text(data)
            write(path/'build.json',base)
            write(path/'原提案.json',proposal)
        else:assert read(path/'原提案.json')==proposal and read(path/'build.json')==base
        assert all(sha(m/k)==h for k,h in base['source'].items())
        sp.run([sys.executable,'-B','-c',"import sys;sys.path.insert(0,'finish');from native import build;print(build().name)"],cwd=m,check=True)
    return m
def row(U,name,t,at,end):
    p=U/'统一闭环/来源'/t;m=U/'统一闭环/实验'/name/'模型'
    inputs=read(p/'manifest.json');assert all(sha(p/k)==h for k,h in inputs.items())
    a=metadata(p,at)
    assert at>0 and end>=at and (p/'finish'/f'trajectory.csv.at_{at}').is_file()
    target=m.parent/(t+'_'+str(at)+'_'+str(end))
    assert not target.exists()and logbelow(p)>8.
    record=dict(tag=t,proposal=read(m.parent/'原提案.json'),sources=sha(m.parent/'build.json'),driver=sha(Path(__file__)),
        at=at,last=end,station=inputs[f'finish/trajectory.csv.at_{at}'],source=sha(p/'manifest.json'),raw=read(OUT/'起点'/(t+'.json'))['raw'],
        history=a,job=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),score=False,from_tray=False)
    write(target/'登记.json',record)
    flags=sum(int(a[key])<<k for k,key in enumerate(['reset','support','prior_work','verify','reverse']))
    os.environ.update(J35_SLICE=str(flags),J35_LAST_SLICE=str(end))
    os.chdir(m)
    run(m,p,target/'记录',at)
    flush=ctypes.CDLL(None).fflush;flush.argtypes=[ctypes.c_void_p];flush.restype=ctypes.c_int
    if flush(None):raise OSError('flush')
def result(U,name,t,at,end):
    root=U/'统一闭环';p=root/'来源'/t;g=root/'实验'/name/(t+'_'+str(at)+'_'+str(end))
    d=g/'记录';stamp=read(g/'登记.json');rec=read(d/'receipt.json');run0=read(d/'run.json')
    assert stamp['sources']==rec['build'] and not rec['scored']and not run0['warnings']
    assert stamp['raw']==read(OUT/'起点'/(t+'.json'))['raw']
    groups=table(d/'trace.csv.forces');truth=table(p/'finish/trajectory.csv.forces')
    assert groups and int(groups[0]['index'])==at
    pos=sum(int(x['steps'])for x in truth if 0<=int(x['index'])<at)
    streams={};data={}
    for local,origin,w,stride in [('2.f64','2.f64',22,1),('thread.f64','finish/m2_steps.f64',18,1),
          ('trace.csv.sensing','finish/trajectory.csv.sensing',14,32),('trace.csv.guard','finish/trajectory.csv.guard',78,32)]:
        x=raw(d/local,w);data[local]=x
        original=raw(p/origin,w)[pos//stride:pos//stride+len(x)]
        n=min(len(original),len(x));bad=np.flatnonzero(np.any(original[:n].view('<u8')!=x[:n].view('<u8'),axis=1))
        first=n if not len(bad)else int(bad[0])
        streams[local]=dict(start=pos//stride,count=len(x),unchanged=first,sha=digest(x),prefix=digest(x[:first]))
    a=data['2.f64'];z=data['thread.f64'];g0=data['trace.csv.guard']
    assert len(a)==len(z)==sum(int(r['steps']) for r in groups if int(r['index'])>=0)
    by={k:table(d/('trace.csv.'+k))for k in ['reserve','regrasp','events','gap','qualification','preload','datum','lock','policy']}
    vals=[];idx=0
    for r in groups:
        j=int(r['index']);n=int(r['steps']);op=int(r['act'])
        if j<0 or n<=0:continue
        f=a[idx:idx+n];b=z[idx:idx+n];idx+=n
        if op not in (4,5,6,12,3)and float(r['min_stop'])<=0:continue
        x=f[:,[19,13,7]];guard=g0[g0[:,1]==j];tm=f[:,[20,14,8]].sum(axis=1)*.001
        it=np.cumsum(np.r_[0.,tm])
        vals.append(dict(j=j,kind=op,steps=n,first=idx-n,end_mm=float(r['depth1']),delta_mm=float(r['depth1'])-float(r['depth0']),
           ring_deg=math.degrees(float(r['spin1'])-float(r['spin0'])),finger_N=x.max(0).tolist(),
           peak100_N=window(x) if n>=768 else None,guard_N=guard[:,58:61][:,::-1].max(0).tolist() if len(guard)else None,
           mean_torque_peak_Nm=float(np.max(it[768:]-it[:-768])/768.) if n>=768 else None,thread_peak_N=float(b[:,9].max()),stop=[float(b[:,10].min()),float(b[:,10].max())],
           guide_N=float(r['max_guide']),no_ring=int(r['no_ring']),contact=int(r['hand_contact_steps'])))
    digits=a[:,[19,13,7]]
    doc=dict(stamp=stamp,signals=by,motion=vals,record=sha(d/'run.json'),receipt=sha(d/'receipt.json'),streams=streams,
        n=len(a),seconds=len(a)/7680.,stop=run0['decision'],end_mm=float(z[-1,16]),end_load_N=float(z[-1,10]),peak_N=digits.max(0).tolist(),
        peak100_N=window(digits),over30_s=float(np.count_nonzero(digits.max(1)>30.)/7680),
        fixed_steps=int(np.count_nonzero(a[:,[9,15,21]].max(1)>0)),wire_bytes=(d/'cable_hand.f64').stat().st_size)
    out=OUT/'短段'/name/(g.name+'.json');write(out,doc)
    print('slice',t,at,end,'steps',len(a),'shared',*[w['unchanged']for w in streams.values()],'stop',run0['decision'])
    for s in vals:
        if s['kind']not in (6,5):continue
        print(s['j'],round(s['end_mm'],5),round(s['ring_deg'],3),'peak',np.round(s['finger_N'],2),'100ms',round(max(s['peak100_N']or[0]),2),'load',np.round(s['stop'],2))
    print('events',by['events'],'open',[(x['open'],x['original'],x['work'],x['views'],x['release'])for x in by['regrasp']])
if __name__=='__main__':
    assert __debug__;U=Path(sys.argv[1]).resolve();op,name=sys.argv[2:4]
    if op=='build':
        from 策略 import policy
        make(U,name,policy(U,name))
    else:
        t=sys.argv[4];at,end=map(int,sys.argv[5:7])
        if op=='run':row(U,name,t,at,end)
        else:assert op=='read';result(U,name,t,at,end)
