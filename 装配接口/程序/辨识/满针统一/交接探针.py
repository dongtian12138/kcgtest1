"""Unscored, fresh dynamics from the recorded start of the axial handoff.
Record the individual forces behind the scalar guide-normal maximum.
All truth variables are routed to logs strictly after the physical step."""
from 试段 import *
from 指令 import once
import time
def instrument(c):
    k='    for(int j=at;j<count;j++){'
    c=once(c,k,'''    std::ofstream sides(std::string(log)+".side",std::ios::binary);
    std::ofstream hot(std::string(log)+".point");
    double maximum_guide=-1.;
    hot<<"step,k,a,b,owner0,owner1,gap,normal,fx,fy,fz,px,py,pz"<<std::setprecision(16)<<std::endl;
'''+k)
    k='            p.step(a.carried);'
    return once(c,k,k+'''
            {
                const auto& side=p.row[GUIDE];
                const auto& contact=p.row[THREAD];
                const auto T=p.socket_inv*p.body;
                const auto R=p.socket_inv*p.ring;
                const double arow[]={double(j),d->time,double(side.n),side.normal,side.peak,side.gap,
                   side.force[0],side.force[1],side.force[2],side.moment[0],side.moment[1],side.moment[2],
                   contact.normal,p.row[ITEM].normal,p.row[NUT].normal,-T.p[2],T.p[0],T.p[1],
                   T.r[2],T.r[5],T.r[8],d->qpos[28],d->qpos[29],-R.p[2]};
                sides.write((const char*)arow,sizeof(arow));
                if(!sides)throw std::runtime_error("guide log");
                if(side.normal>maximum_guide && side.normal>0.){
                    maximum_guide=side.normal;
                    for(int k=0;k<p.first;++k){
                        auto& hit=d->contact[k];
                        int ga=hit.geom[0],gb=hit.geom[1];
                        if(ga<0||gb<0)continue;
                        int x=p.m->geom_bodyid[ga],y=p.m->geom_bodyid[gb];
                        if((x!=p.sys.shell && y!=p.sys.shell)||std::max(p.sys.tip.at(ga),p.sys.tip.at(gb))>=0)continue;
                        double raw[6]{};mj_contactForce(p.m,d,k,raw);
                        if(raw[0]<=0.)continue;
                        R3 A;std::copy_n(hit.frame,9,A.data());
                        const double sign=(y==p.sys.tool||y==p.sys.ring)?.001:-.001;
                        auto pos=p.socket_inv.apply(v3(hit.pos));
                        auto force=scale(sign,map3(p.socket_inv.r,map3(transpose(A),v3(raw))));
                        hot<<(step+1)<<','<<k<<','<<ga<<','<<gb<<','<<x<<','<<y<<','<<hit.dist<<','<<raw[0]*.001;
                        for(double z:force)hot<<','<<z;
                        for(double z:pos)hot<<','<<z;
                        hot<<'\n';
                    }
                }
            }'''.replace("hot<<'\n';","hot<<'\\n';"))
def build(v,method):
    m=cmodel(v);folder=D/v/'交接仪表'/method
    folder.mkdir(exist_ok=True,parents=True)
    f=m/'finish';sdk=Path(mj.__file__).resolve().parent
    name=folder/'entry.cpp';lib=folder/'meter.so'
    s=(f/'continuous.cpp').read_text()
    if method!='stock':
        from 换握控制 import variant
        s=variant(s,method)
    truthless=hashlib.sha256(s.encode()).hexdigest()
    k='    for(int j=at;j<count;j++){'
    cut=instrument(s)
    cut=once(cut,k,k+'''
        if(j>std::stoi(std::getenv("J35_LAST_SLICE")))return;''')
    with (folder/'锁').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            name.write_text(cut)
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic',
             '-I'+str(f),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(m/'physics'),'-I'+str(m/'control'),
             name,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(f),'-o',lib],check=True)
        assert name.read_text()==cut
        note=dict(candidate=truthless,observer=sha(name),lib=sha(lib),parent=spec(v)['root'])
        if not (folder/'构建.json').exists():write(folder/'构建.json',note)
        assert read(folder/'构建.json')==note
    return lib
def files(v,t,method,end):
    label=Path('交接探针')/method/(t+'_'+str(end))
    return D/v/label,O/v/label.with_suffix('.json')
def run(v,t,method,end):
    p,g,o=paths(v,t);m=cmodel(v)
    assert 3<=end<=18 and read(o/'登记.json')['from_tray']
    x,e=files(v,t,method,end);d=x/'记录'
    safety(D,308)
    lib=build(v,method);b=x/t
    if not d.exists():
        inputs={}
        for k in ['input.json','start/live.mjb','start/arm.mjb','start/carry.npz','harness.json','wire_contact.json',
                  'pickup/prefix.json','pickup/depth.npz','finish/request.json']+(['orbit.json']if (p/'orbit.json').exists()else[]):
            h=b/k;h.parent.mkdir(exist_ok=True,parents=True);h.symlink_to(p/k);inputs[k]=sha(h)
        write(x/'登记.json',dict(scored=False,controller=read(lib.parent/'构建.json'),case=t,inputs=inputs,operator=sha(Path(__file__)),end=end))
        os.environ.update(J35_LAST_SLICE=str(end))
        d.mkdir()
        print('handoff',v,t,method,end,flush=True)
        call(m,b,d,0,lib)
    compare(v,t,method,end)
def compare(v,t,method,end):
    p,g,o=paths(v,t);x,note=files(v,t,method,end);d=x/'记录'
    r=read(x/'登记.json');assert not r['scored'] and not read(d/'run.json')['warnings']
    assert all(sha(p/k)==h for k,h in r['inputs'].items())
    rows=lines(d/'trace.csv.forces')
    q=raw(d/'trace.csv.side',24);b=raw(d/'2.f64',22)
    assert len(q)==len(b)==sum(int(x['steps'])for x in rows if int(x['index'])>=0)
    assert np.all(np.isfinite(q))
    checks={}
    for a,z,w in [('2.f64',g/'2.f64',22),('thread.f64',p/'finish/m2_steps.f64',18),
       ('trace.csv.guard',p/'finish/trajectory.csv.guard',78),('trace.csv.sensing',p/'finish/trajectory.csv.sensing',14),
       ('trace.csv.poses',p/'finish/trajectory.csv.poses',31),('trace.csv.mesh',p/'finish/trajectory.csv.mesh',4)]:
        y=raw(d/a,w);orig=raw(z,w);count=min(len(y),len(orig))
        f=np.flatnonzero((orig[:count].view('u8')!=y[:count].view('u8')).any(axis=1))
        j=int(f[0])if len(f)else count
        if method=='stock':assert j==len(y)>0,(a,j,len(y))
        checks[a]=dict(matched=j,steps=len(y),stamp=sha(d/a))
    peak=int(q[:,3].argmax())
    selected=[x for x in lines(d/'trace.csv.point')if int(x['step'])==peak+1]
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    for z in selected:
        for k in ('a','b'):
            z['part_'+k]=model.geom(int(z[k])).name
    check=np.sum([[float(z[k])for k in ['normal','fx','fy','fz']]for z in selected],axis=0)
    assert np.allclose(check,np.r_[q[peak,3],q[peak,6:9]],rtol=0.,atol=1.e-7)
    tilt=np.degrees(np.arctan2(np.linalg.norm(q[:,18:20],axis=1),abs(q[:,20])))
    arms=np.linalg.norm(q[:,6:9],axis=1)
    hold=q[:,0]==3
    def desc(w):
        return dict(steps=len(w),support_over100_ms=np.count_nonzero(w[:,3]>100.)/7.68,
            maximum_N=w[:,3].max(),single_N=w[:,4].max(),guide_net_max_N=np.linalg.norm(w[:,6:9],axis=1).max(),
            thread_max_N=w[:,12].max(),thread_end_N=w[-1,12],start_depth=w[0,15],end_depth=w[-1,15],
            end_ring=w[-1,23],start_ring=w[0,23],min_gap_mm=w[:,5].min())
    phases={str(int(k)):desc(q[q[:,0]==k])for k in np.unique(q[:,0])}
    size=read(d/'run.json')
    a=dict(scored=False,t=t,v=v,method=method,turn=end,checks=checks,paper=sha(x/'登记.json'),code=sha(Path(__file__)),
         record=sha(d/'trace.csv.side'),directions=sha(d/'trace.csv.point'),hot=selected,peak_step=peak+1,peak_time=q[peak,1],
         active_count=len(selected),candidate_count=int(q[peak,2]),scalar_N=q[peak,3],peak_contact_N=q[peak,4],
         net_N=arms[peak],net_components=q[peak,6:9].tolist(),moment_Nmm=q[peak,9:12].tolist(),tilt_degrees=tilt[peak],
         end_tilt=tilt[-1],peak_tilt=tilt.max(),min_gap_at_peak_mm=q[peak,5],phase=phases,run=size['decision'],
         alarms=lines(d/'trace.csv.events'),finger_peak=b[:,[19,13,7]].max(0).tolist(),disk_free_GiB=shutil.disk_usage(D).free/2**30)
    write(note,a)
    print(v,t,method,'steps',len(q),'sum,one,net',np.round([a['scalar_N'],a['peak_contact_N'],a['net_N']],5),
         'tilt',round(a['end_tilt'],5),'tip',np.round(a['finger_peak'],2),'end',round(q[-1,15],5),'thread',round(q[-1,12],4))
if __name__=='__main__':assert __debug__;run(*sys.argv[1:4],int(sys.argv[4]))
