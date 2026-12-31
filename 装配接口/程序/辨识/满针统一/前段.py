"""Create extra read-only pre-grasp stations by replaying a prefix.
Trial inputs contain no future pose, load or nonlinear solver state."""
from 试段 import *
def initial(v,t):
    m=cmodel(v);u,g,o=paths(v,t);dest=D/v/'登记前'/t
    f=D/v/'工位源'/t
    assert not dest.exists()
    safety(D,309)
    lib=tool(v,'observation')
    dest.mkdir(parents=True)
    os.environ.update(J35_SLICE='0',J35_LAST_SLICE='12')
    call(m,u,dest,0,lib)
    observe(v,t)
def observe(v,t):
    m=cmodel(v);u,g,o=paths(v,t);dest=D/v/'登记前'/t
    f=D/v/'工位源'/t
    sr=lines(dest/'trace.csv.forces')
    assert int(sr[0]['index'])==0 and int(sr[-1]['index'])==12
    times=sum(int(x['steps']) for x in sr)
    logs={}
    for prefix,main,w,stride in [('2.f64',g/'2.f64',22,1),('thread.f64',u/'finish/m2_steps.f64',18,1),
       *[('trace.csv.'+q,u/('finish/trajectory.csv.'+q),k,r)for q,k,r in [('guard',78,32),('sensing',14,32),('allocation',24,32),('poses',31,1),('mesh',4,1)]]]:
        b=raw(dest/prefix,w);a=raw(main,w)
        assert len(b)==times//stride
        logs[prefix]=sha(dest/prefix)
        assert logs[prefix]==hashlib.sha256(a[:len(b)].view('u1')).hexdigest(),prefix
    keys=['start/live.mjb','start/arm.mjb','start/carry.npz','input.json','harness.json','wire_contact.json',
           'finish/request.json','pickup/prefix.json','pickup/depth.npz']
    if (u/'orbit.json').exists():keys.append('orbit.json')
    y={}
    for q in keys:
        p=f/q;p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():p.symlink_to(u/q)
        y[q]=sha(p)
    for j in (1,3,7,9,10):
        r=f'finish/trajectory.csv.at_{j}';z=f/r
        if not z.exists():z.symlink_to(dest/f'trace.csv.at_{j}')
        y[r]=sha(z)
    write(f/'登记.json',dict(driver=sha(Path(__file__)),state=y,streams=logs,steps=times,source=sha(u/'manifest.json'),pilot=False,
          notes='Exact nominal suffix before command testing, no full-episode claim.'))
    write(o/'前段重合.json',read(f/'登记.json'))
    print(t,'prefix matched',times,len(logs),list(y)[-5:])
def attempt(v,t,j,last,mode):
    name=idname(t,j,last);d=D/v/'前试'/mode/name
    safety(D,309)
    src=D/v/'工位源'/t;r=read(src/'登记.json')
    assert r['driver']==sha(Path(__file__)) and all(sha(src/k)==q for k,q in r['state'].items())
    assert not d.exists() and j in (1,3,7,9,10)
    m=cmodel(v);lib=tool(v,mode)
    d.mkdir(parents=True)
    write(d/'登记.json',dict(motion=read(lib.parent/'build.json'),station=sha(src/'登记.json'),case=t,method=mode,start=j,last=last,scored=False,time=now()))
    os.environ.update(J35_SLICE='0',J35_LAST_SLICE=str(last))
    a=d/'记录';a.mkdir()
    call(m,src,a,j,lib)
    review(v,t,j,last,mode)
def review(v,t,j,last,mode):
    name=idname(t,j,last);d=D/v/'前试'/mode/name;work=d/'记录'
    main,g,o=paths(v,t)
    x=raw(work/'2.f64',22);q=raw(work/'thread.f64',18)
    offset=sum(int(r['steps'])for r in lines(main/'finish/trajectory.csv.forces') if 0<=int(r['index'])<j)
    assert len(x)==len(q)
    a=raw(g/'2.f64',22)[offset:offset+len(x)]
    k=min(len(a),len(x))
    diff=np.flatnonzero((a[:k].view('u8')!=x[:k].view('u8')).any(1))
    same=int(diff[0])if len(diff)else k
    assert same and (mode!='exact'or same==len(x))
    data=blocks(work)
    result=dict(config=read(d/'登记.json'),status=read(work/'run.json'),rows=len(x),first_change=same,measured=sha(work/'2.f64'),
       main=sha(main/'manifest.json'),moments=data,alerts=lines(work/'trace.csv.events'),max_N=x[:,[19,13,7]].max(0).tolist(),
       fixture=int(np.count_nonzero(x[:,[21,15,9]])),stop_N=float(q[-1,10]),depth_mm=float(q[-1,16]),score=False)
    write(O/v/'前试'/mode/(name+'.json'),result)
    print(name,mode,same,'max',np.round(result['max_N'],2),'plate',result['fixture'],'alarms',len(result['alerts']),'end',round(result['depth_mm'],5))
    from 载荷 import report
    report(data,5)
if __name__=='__main__':
    assert __debug__;v,t=sys.argv[2:4];func=globals()[sys.argv[1]]
    func(v,t,*([int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]]if len(sys.argv)>4 else []))
