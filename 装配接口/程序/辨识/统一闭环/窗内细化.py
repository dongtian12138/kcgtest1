"""Audit the actual maximal impulse windows of a full ground run.
A temporal refinement is conditional on the recorded actuator history.
It can disprove numerical stability. It cannot replace a trial result."""
from 支点 import *
from 指令与驱动 import raw
from 同握验算 import digest
from 受力全窗 import HZ,COLS,worst
import inspect,math,numpy as np,fcntl
import 单抓多窗 as core

def unique(s,k,repl):
    assert s.count(k)==1,k
    return s.replace(k,repl)
def build(u,v):
    m=u/v/'新策略/联试整程/A/模型';dst=u/'统一闭环/细化'/v
    dst.mkdir(parents=True,exist_ok=True)
    src=m/'finish/continuous.cpp'
    key='    for(int j=at;j<count;j++){'
    assert src.read_text().count(key)==1 and 'One continuous, sensed maneuver per grasp.'in src.read_text()
    driver=core.original.compile_window
    stamp=dict(base=sha(src),sensor=sha(m/'finish/station.hpp'),loader=sha(Path(core.__file__)),
          template=sha(Path(core.original.__file__)),code=hashlib.sha256(inspect.getsource(build).encode()).hexdigest())
    t=unique(inspect.getsource(driver),'str(f),str(sdk/','str(f),*flags(src),str(sdk/')
    anchor="    anchor='    if(at)Station(source,true).visit(at,p,memory,a,sensor,wrist,out);'"
    prelude="""    if(at>0){
        reversed_sectors=std::atoi(std::getenv("J35_CHECK_REVERSED"));
        reverse_done=reversed_sectors>0;
        reverse_next=std::atoi(std::getenv("J35_CHECK_DIRECTION"))!=0;
    }
"""
    t=unique(t,anchor,'    s=s.replace('+repr(key)+','+repr(prelude+key)+')\n'+anchor)
    needle='        std::ifstream sample(scratch+"/actions",std::ios::binary);'
    t=unique(t,needle,'''        {
            std::ifstream input(scratch+"/lip",std::ios::binary);
            input.read((char*)p.interface.reversed,sizeof(p.interface.reversed));
            if(!input)throw std::runtime_error("missing seal history");
        }
'''+needle)
    hook='if(index_probe==first0)Station(scratch+"/event",false).visit(at,p,memory,a,sensor,wrist,out);'
    t=unique(t,hook,'''if(index_probe==first0){
                Station(scratch+"/event",false).visit(at,p,memory,a,sensor,wrist,out);
                std::ofstream lip(scratch+"/lip",std::ios::binary);
                lip.write((const char*)p.interface.reversed,sizeof(p.interface.reversed));
                if(!lip)throw std::runtime_error("seal latches");
            }''')
    env=dict(vars(core.original),flags=core.flags)
    with (dst/'build.lock').open('a')as lck:
        fcntl.flock(lck,fcntl.LOCK_EX)
        p=dst/'build.json';lib=dst/'probe.so'
        if not p.exists():
            exec(compile(t,'<one-grasp-numerical-audit>','exec'),env)
            assert env['compile_window'](m,dst)==lib
            write(p,dict(**stamp,binary=sha(lib),cpp=sha(dst/'probe.cpp')))
        assert read(p)==dict(**stamp,binary=sha(lib),cpp=sha(dst/'probe.cpp'))
    return lib

def plan(k,ms,early):
    # Include a buffer on both sides, preserving the actual 100 ms
    # support interval even when its peak straddles an action boundary.
    x=max(k['all'],key=lambda a:a['windows'][str(ms)]['N'])
    item=x['windows'][str(ms)]
    assert item['from_step']['stage']==item['to_step']['stage']==2,'selected peak lies before finish'
    index=item['highest']['stage_step']
    first=math.floor(item['begin'])-4*early
    end=math.ceil(item['end'])-4*early
    assert first<=index<end
    return dict(ms=ms,finger=x['finger'],target=index,left=first-46,right=end+46,peak_N=item['N'])

def run(u,v,t,ms):
    e=u/v/'新策略/联试整程';m=e/'A/模型';g=BASE.parent/v/'地面';r=e/'整程'/t
    meter=r.with_name(t+'-meter');f=r/'finish'
    desc=g/'受力全窗'/(t+'.json');z=read(desc)
    assert z['trial']==sha(r/'manifest.json')and z['source']==sha(g/'整程'/desc.name)
    assert sha(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
    assert all(sha(m/k)==h for k,h in read(r/'input.json')['source'].items())
    signal=raw(meter/'2.f64',22)
    assert not signal[:,[21,15,9]].any(),'resolve simultaneous fixture load first'
    request=plan(z,ms,z['early_steps'])
    first,last,at=[request[k]for k in ('left','right','target')]
    assert 0<first<last<=len(signal)
    rows=table(f/'trajectory.csv.forces');entries=[];n=0
    for row in rows:
        j=int(row['index']);act=int(row['act']);count=int(row['steps'])
        if j<0 or count==0:continue
        entries.append((j,act,n,n+count));n+=count
    assert n==len(signal)
    # A pulse or quiet phase lacks the current observation history at
    # a transfer-only checkpoint. Start at the preceding actual turn.
    turn,_,start,_=max((q for q in entries if q[1]==6 and q[2]<=first),key=lambda q:q[2])
    phase,mode,_,_=next(q for q in entries if q[2]<=at<q[3])
    station=f/f'trajectory.csv.at_{turn}';h=read(r/'manifest.json')
    assert sha(station)==h['finish/'+station.name]
    hist=[a for a in table(f/'trajectory.csv.policy')if a['record']=='turn'and int(a['index'])<=turn]
    assert int(hist[-1]['index'])==turn
    previous=sum(float(a['command_deg'])<0 for a in hist[:-1]);direction=int(float(hist[-1]['command_deg'])<0)
    # Only reconstruct direction flags that are outside the station.
    os.environ.update(J35_CHECK_REVERSED=str(previous),J35_CHECK_DIRECTION=str(direction))
    lib=build(u,v);folder=lib.parent/t/str(ms);folder.mkdir(parents=True,exist_ok=True)
    levels=[1,2,4,8,16,32,64]if ms==0 else [1,2,4,8,16,32]
    details=dict(version=v,case=t,selection=request,station=sha(station),capture_stage=turn,stage=phase,act=mode,
        history=[previous,direction],original=h['finish/trajectory.csv.policy'],start=start,
        probe=sha(lib.parent/'build.json'),source=sha(desc),levels=levels,full_score=False)
    if not(folder/'plan.json').exists():write(folder/'plan.json',details)
    assert read(folder/'plan.json')==details
    a=first-start;b=last-start
    def execute(scale):
        d=folder/('original'if not scale else str(scale))
        if d.exists()and not(d/'run.json').exists():
            raise FileExistsError('incomplete replay retained '+str(d))
        return core.execute(m,r,lib,d,folder,turn,a,b,scale)
    y=execute(0);assert len(y)==b
    assert digest(y)==digest(signal[start:last]),'nominal 22-column replay differs'
    exact={}
    for key,w in [('guard',78),('sensing',14),('allocation',24),('mesh',4),('poses',31)]:
        stride=32 if key in ('guard','sensing','allocation')else 1
        sub=raw(folder/'original'/('trace.csv.'+key),w)
        total=raw(f/('trajectory.csv.'+key),w)
        if stride==32:
            i=int(np.searchsorted(total[:,0],sub[0,0]))
            assert abs(i-start//stride)<=1
        else:i=start
        pref=total[i:i+len(sub)]
        assert abs(len(sub)-(last//stride-start//stride))<=1 and digest(pref)==digest(sub),key
        exact[key]=dict(rows=len(sub),start=i,sha=digest(sub))
    # The checkpoint itself is a live, independent integration before the
    # peak. A factor of one must reproduce every observed bit once again.
    assert (folder/'lip').stat().st_size==128
    print(t,ms,'nominal verified',turn,phase,start,last,flush=True)
    observations=[]
    for factor in levels:
        q=execute(factor);rate=HZ*factor
        assert len(q)==(last-first)*factor and np.max(abs(q[:,1]-1./rate))<1.e-10
        assert np.max(abs(q[factor-1::factor,0]-signal[first:last,0]))<1.e-6
        if factor==1:assert digest(q)==digest(signal[first:last])
        assert not q[:,[21,15,9]].any()
        force=q[:,COLS];mx=force.argmax(0)
        selected=[0,1,10]+([100]if ms else [])
        windows={str(n):[worst(force[:,j],n*factor)[0]for j in range(3)]for n in selected}
        if factor==1:assert abs(max(windows[str(ms)])-request['peak_N'])<2e-5
        idx=int(force.max(1).argmax());which=int(force[idx].argmax())
        k=2-which;history=raw(folder/str(factor)/'digits.f32.split',24,4).reshape(-1,3,8)
        contact=history[idx,k]
        assert len(history)==len(force)
        assert abs(float(contact[2]+contact[3])+q[idx,8+6*k]*.001)<1.e-6
        observations.append(dict(factor=factor,hz=rate,steps=len(q),raw=digest(q),physical_ms=1000.*len(q)/rate,
            highest='F'+str(which+1),original_tick_near_peak=first+idx//factor,peak_offset_ms=((mx+1)/rate*1.e3).tolist(),
            peak_N=windows['0'],window_N=windows,impulse_Ns=(force.sum(0)/rate).tolist(),
            contact_count=int(contact[7]),ring_normal_N=float(q[idx,5+6*k]),point_max_N=float(q[idx,6+6*k]),
            geometry_Nm=-float(contact[2]),friction_Nm=-float(contact[3]),over30_ms=float((force.max(1)>30).sum()/rate*1000)))
        print(t,ms,'x',factor,'max',round(max(windows[str(ms)]),4),flush=True)
    badge=dict(**details,recorder=sha(Path(__file__)),check=exact,nominal=digest(y),first_time=float(signal[first,0]),
          last_time=float(signal[last-1,0]),inputs={k:sha(folder/k)for k in ['actions','lip','event']},
          sequence=observations,grade_preserved=True,interpretation='Same local drive samples, actual dynamics. Fixed commands only inside the diagnostic window. Not a closed-loop pass.')
    write(g/'步长细化'/t/(str(ms)+'.json'),badge)
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:print(build(u,sys.argv[2]).name)
    else:
        for ms in sys.argv[4:]:run(u,sys.argv[2],sys.argv[3],int(ms))
