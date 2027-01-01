"""Unscored closed loops from a completed action checkpoint. Do not read a
reference action, load or depth after the selected checkpoint into control."""
from 公用 import *
from 进度 import raw,lines
from 载荷 import blocks
from 续到撤手 import once
from 几何 import flags
import numpy as np,mujoco as mj,ctypes,fcntl,tempfile
def control(v,mode):
    if mode=='exact':return (cmodel(v)/'finish/continuous.cpp').read_text()
    from 指令 import propose
    return propose(v,mode)
def tool(v,mode):
    spec(v)
    m=cmodel(v);h=m/'finish';where=D/v/'短测库'/mode
    where.mkdir(parents=True,exist_ok=True)
    src=control(v,mode)
    # Only for independent, bounded trials. Extra information is written
    # after the decision and may not affect motion.
    mark='    for(int j=at;j<count;j++){'
    cut=once(src,mark,'''    if(!std::getenv("J35_LAST_SLICE"))throw std::runtime_error("pilot only");
    const int until=std::stoi(std::getenv("J35_LAST_SLICE"));
    if(auto old=std::getenv("J35_SLICE")){
        reversed_sectors=std::stoi(old);
        reverse_done=reversed_sectors>0;
    }
    for(int j=at;j<count;j++){
        if(j>until&&!release.passed)return;''')
    lib=where/'slice.so';c=where/'slice.cpp'
    with (where/'lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if 'struct LastGrip {'in cut and (not lib.exists() or 'J35_BOUNDARY_IO' in c.read_text()):
            from 段间保存 import instrument
            cut=instrument(cut)
            if 'const bool settling=mark.phase==2.;'in cut:
                from 段间保存 import recovery_point
                cut=recovery_point(cut)
        from 持握 import change_pinch
        stock=(m/'control/load_guard.hpp').read_text()
        desired=change_pinch(mode,stock)
        header=where/'load_guard.hpp'
        if desired!=stock:
            if not lib.exists():header.write_text(desired)
            assert header.read_text()==desired
        else:assert not header.exists()
        # Use an explicitly identified local geometry header only in
        # ungraded witness diagnostics. All reference builds continue
        # to use their original immutable header.
        isolated=where/'plant.hpp'
        if mode.startswith('witness_'):
            from 同面见证 import revision
            target_header=revision((h/'plant.hpp').read_text())
            if not lib.exists():isolated.write_text(target_header)
            assert isolated.read_text()==target_header
        else:assert not isolated.exists()
        if not lib.exists():
            c.write_text(cut)
            sdk=Path(mj.__file__).resolve().parent
            assert mj.__version__=='3.3.7'
            sp.run(['g++','-std=c++17','-march=native','-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic',
                    '-I'+str(h),'-O3','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(m/'physics'),'-I'+str(m/'control'),
                    c,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),*flags(h),'-o',lib],check=True)
        assert c.read_text()==cut
        specdoc=dict(base=sha(O/v/'定版.json'),mode=mode,binary=sha(lib),bounded=sha(c),program=hashlib.sha256(src.encode()).hexdigest())
        if desired!=stock:specdoc['regulator']=sha(header)
        if isolated.exists():
            specdoc['isolated_contact']={'base':sha(h/'plant.hpp'),'variant':sha(isolated)}
        if ('install_band('in src and not (m/'finish/外环角观测.py').exists()) or ('install_rear('in src and not(m/'finish/后盘轴向.py').exists()):
            from 视觉落指 import ids
            specdoc['optics']=ids(m,mode)
        if not (where/'build.json').exists():write(where/'build.json',specdoc)
        assert read(where/'build.json')==specdoc
    return lib
def idname(t,j,last):return f'{t}_{j}_{last}'
def points(v,t,j,last,mode):
    name=idname(t,j,last)
    x=D/v/'试段'/mode/name
    return x,x/'记录',O/v/'试段'/mode/(name+'.json')
def call(m,u,target,at,lib):
    sys.path[:0]=[str(m/'finish'),str(m)]
    from twin import sensor
    spec_camera=read(m/'finish/protocol.json')
    for s in spec_camera['inputs'].values():sensor.blocks[s['tag']]=tuple(s['camera'])
    src=AD/'程序/峰段复核.py'
    obs=once(src.read_text(),'    rc=screw(m._address',"""    from 光学接口 import install
    optical_handle=install(so,m,trial,path/'camera')
    rc=screw(m._address""")
    obs=once(obs,"    if rc and msg.value!=b'rotation exhausted':raise ValueError(msg.value)",
             "    if rc and not msg.value:raise ValueError('missing reason')")
    obs=once(obs,"    (path/'run.json').write_text(","    np.savetxt(path/'motion.csv',result,delimiter=',')\n    (path/'run.json').write_text(")
    if (lib.parent/'build.json').exists() and 'optics'in read(lib.parent/'build.json'):
        from 视觉落指 import local as install_angular,ids
        current=read(lib.parent/'build.json')
        optical_mode=current.get('mode')
        assert ids(m,optical_mode)==current['optics']
        obs=once(obs,'    from 光学接口 import install','    install=install_angular(m_path)')
    local=dict(__file__=str(src),__name__='pilot',m_path=m)
    if 'install_angular'in obs:local['install_angular']=lambda path:install_angular(path,optical_mode)
    exec(compile(obs,str(src),'exec'),local)
    os.environ.update(J35_WINDOW_THREAD='1',J35_BEARING_LOG=str(target/'bearing.f64'),J35_REPLAY_DISPLAY=str(W/'交付件/校正双环境/回放数据'))
    for x in ['KCG_ORIGINAL','J35_COMPARE_MOTOR','F_ORBIT_LEDGER','F_ORBIT','J35_REPLAY_END','F_LESS_SUPPORT']:os.environ.pop(x,None)
    if (u/'orbit.json').exists():os.environ['F_ORBIT_LEDGER']=str(target/'orbit.f64')
    if fifth(m.parents[1].name):os.environ['J599_INLET_TRACE']=str(target/'inlet.f64')
    os.chdir(m)
    local['run'](m,u,target,at,4,lib)
    assert ctypes.CDLL(None).fflush(None)==0
    assert not(target/'camera/band.error').exists()
    assert not read(target/'run.json')['warnings']
def launch(v,t,j,last,mode):
    # A bounded single stroke plus its short decision sequence needs
    # less than a GiB. Preserve the 300 GiB hard floor and headroom for
    # other supervised runs even while closing earlier records.
    # The existing continuation launcher also admits up to two more
    # drive cycles at 307 GiB. Use the same reserve when starting in
    # a clearance phase that has no post-turn checkpoint available.
    safety(D,307 if last-j<=35 else 309)
    m=cmodel(v);u,g,info=paths(v,t);x,d,path=points(v,t,j,last,mode)
    first=u/'finish';past=lines(first/'trajectory.csv.policy');stamp=first/f'trajectory.csv.at_{j}'
    assert j>0 and last>=j and stamp.stat().st_size>8192 and not x.exists()
    assert read(first/'request.json')['actions'][j][0]==6
    earlier=[r for r in lines(first/'trajectory.csv.forces') if 0<=int(r['index'])<j]
    assert earlier and int(earlier[-1]['index'])<j
    # P01 has no independent stored seal flags. Limit pilot initial states
    # to the loading side, or replay from before first shoulder crossing.
    if fifth(v):
        assert spec(v)['physical_history']==1016 and 'mjSTATE_INTEGRATION'in (m/'finish/station.hpp').read_text()
    elif 'p.interface.reversed[n]'not in (m/'finish/station.hpp').read_text():
        assert all(float(r['max_stop'])==0. for r in earlier)
        assert max(float(r['max_depth']) for r in earlier)<15.0114
    prior=sum(r['record']=='turn'and float(r['command_deg'])<0 for r in past if int(r['index'])<j)
    begin=sum(int(r['steps'])for r in earlier)
    files=['input.json','harness.json','wire_contact.json','start/live.mjb','start/arm.mjb','start/carry.npz','pickup/prefix.json','pickup/depth.npz','finish/request.json',f'finish/trajectory.csv.at_{j}']
    if (u/'orbit.json').exists():files.append('orbit.json')
    if (first/f'trajectory.csv.seal_{j}').exists():files.append(f'finish/trajectory.csv.seal_{j}')
    lib=tool(v,mode)
    doc=dict(parent=v,case=t,start=j,end=last,mode=mode,reverse=prior,pre_steps=begin,prior_depth_max=max(float(r['max_depth'])for r in earlier),
       inputs={k:sha(u/k)for k in files},program=read(lib.parent/'build.json'),scored=False,from_tray=False,runner=sha(Path(__file__)),time=now())
    x.mkdir(parents=True);d.mkdir()
    write(x/'登记.json',doc)
    os.environ.update(J35_LAST_SLICE=str(last),J35_SLICE=str(prior))
    print(t,mode,j,last,prior,begin,'unscored',flush=True)
    call(m,u,d,j,lib)
    assert all(sha(u/k)==b for k,b in doc['inputs'].items())
    write(d/'receipt.json',dict(program=doc['program'],registration=sha(x/'登记.json'),source=sha(stamp),scored=False))
def check(v,t,j,last,mode):
    x,d,path=points(v,t,j,last,mode);meta=read(x/'登记.json')
    r=read(d/'receipt.json');assert r['registration']==sha(x/'登记.json') and not r['scored']
    fs=lines(d/'trace.csv.forces')
    assert fs and int(fs[0]['index'])==j
    a=raw(d/'2.f64',22);h=raw(d/'thread.f64',18)
    n=sum(int(k['steps'])for k in fs if int(k['index'])>=0)
    assert n==len(h)==len(a)
    u,g,_=paths(v,t);records=blocks(d)
    streams={}
    for key,y,w,p in [('2.f64',g/'2.f64',22,1),('thread.f64',u/'finish/m2_steps.f64',18,1),
                    ('trace.csv.guard',u/'finish/trajectory.csv.guard',78,32),('trace.csv.sensing',u/'finish/trajectory.csv.sensing',14,32),
                    ('trace.csv.poses',u/'finish/trajectory.csv.poses',31,1),('trace.csv.mesh',u/'finish/trajectory.csv.mesh',4,1)]:
        l=raw(d/key,w);o=meta['pre_steps']//p
        from 封存 import reference_rows
        b=reference_rows(v,t,y,w,o,o+len(l))
        size=min(len(l),len(b))
        indices=np.flatnonzero((b[:size].view('u8')!=l[:size].view('u8')).any(1))
        same=int(indices[0])if len(indices)else size
        if mode=='exact':assert same==len(l), (key,same,len(l))
        streams[key]=dict(sha=sha(d/key),common=same,rows=len(l),available=len(b))
    events=lines(d/'trace.csv.events');approval=[a for a in lines(d/'trace.csv.regrasp')if int(a['release'])]
    state=read(d/'run.json')
    clear=bool(approval and fs[-1]['index']=='-1'and int(fs[-1]['steps'])==23040 and (h[-23040:,9:11]>0.).all()
            and (h[-23040:,13]==128).all()and (h[-23040:,14]>0).all() and not a[-23040:,[16,10,4,21,15,9]].any())
    data=dict(plan=meta,inputs=sha(x/'登记.json'),judge=sha(Path(__file__)),score=False,clear3=clear,turns=records,streams=streams,
        alerts=events,release=approval,reason=state['decision'],count=n,fixture_steps=int((a[:,[21,15,9]]>0).any(1).sum()),
        peak=a[:,[19,13,7]].max(0).tolist(),depth_mm=float(h[-1,16]),stop_N=float(h[-1,10]),pin_pairs=int(h[-1,13]),actuation=lines(d/'trace.csv.qualification'))
    write(path,data)
    print(mode,j,last,'prefix',streams['2.f64']['common'],'of',n,'peak',np.round(data['peak'],2),'depth',data['depth_mm'],'min3s',data['clear3'],'alerts',len(events))
    for t in records:print(t['index'],round(t['advance_mm'],4),round(t['relative_deg'],2),round(t['torque100_Nm'],3),round(sum(t['normal']),3),round(t['max_stop'],1),round(max(t['hand_peak_N']),2))
if __name__=='__main__':
    assert __debug__;job,v,mode=sys.argv[1:4]
    if job=='build':print(tool(v,mode))
    else:globals()[job](v,sys.argv[4],int(sys.argv[5]),int(sys.argv[6]),mode)
