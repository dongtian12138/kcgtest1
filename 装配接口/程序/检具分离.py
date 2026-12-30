"""Independent, instrumented replay of the registered isolated connector.
Keep the complete accepted prefix bitwise, then use the remaining steering
samples to check clearance of the entire rim. Does not replace cycle_ok.
"""
import hashlib,tempfile,importlib.util,csv,shutil,math
from 整圈转动 import home,Model,mj,bench,read,sha,plan,ct,argparse,Path,os,sys,np,import_module,json
here=Path(__file__).resolve().parent
def replace_once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
def compile_trial(src,rad,front):
    with tempfile.TemporaryDirectory()as t:
        cpp=Path(t)/'bench.cpp';py=cpp.with_suffix('.py')
        shutil.copyfile(here/'同轴转动.py',py)
        s=(here/'同轴转动.cpp').read_text()
        s=replace_once(s,'        double forces[GROUPS]{};', '''        double forces[GROUPS]{};
        unsigned long long ids[2]={0,0};''')
        s=replace_once(s,'            forces[kind[i]]+=.001*f[0];','''            forces[kind[i]]+=.001*f[0];
            if(kind[i]==CLIP&&f[0]>0.){ids[0]|=pins[i][0];ids[1]|=pins[i][1];}''')
        s=replace_once(s,'        if(external){\n            o[21]', '''        if(external){
            o[40]=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);
            o[41]=0.;
            for(int i=0;i<GROUPS;i++)if(i!=PAWL&&i!=THRUST)o[41]+=forces[i];
            o[21]''')
        s=replace_once(s,'constexpr int stride=40;','constexpr int stride=42;')
        s=replace_once(s,'if(out[1]<=0. && out[1]-out[2]<=0.){++i;break;}',f'''// The original terminal condition remains a recorded milestone.
            const double top=out[1]+{rad:.17g}*std::sin(out[18]);
            const double nut=top-({front:.17g}+out[2])*std::cos(out[18]);
            if(top<0. && nut<0. && out[41]==0. && out[8]==0. && out[40]==0.){{++i;break;}}''')
        cpp.write_text(s)
        spec=importlib.util.spec_from_file_location('bench_diagnostic',py)
        tmp=importlib.util.module_from_spec(spec);spec.loader.exec_module(tmp)
        return tmp.build(src,False,True),sha(cpp)
def as_sha(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def limits(binary):
    # Socket +z faces out. Ring z is opposite world z. In this local
    # frame the slide moves through +-0.5 mm and the play joint origin
    # is at the leading rim of the plug. Use all vertices, not pitch radius.
    with binary.open('rb')as f:
        want=[]
        for i in range(2):
            n,m=np.fromfile(f,'<i4',2)
            xyz=np.fromfile(f,'<f8',n*3).reshape(-1,3)
            assert xyz.shape==(n,3)and n>10
            f.seek(int(m)*12,1)
            want.append((float(xyz[:,2].max()),float(np.max(np.hypot(xyz[:,0],xyz[:,1])))))
    return want
def envelopes(y,vertex,envelope,front):
    (shell_z,_),(nut_z,nut_r)=vertex
    co=np.cos(y[:,18]);si=np.sin(y[:,18]);D=y[:,1];setback=y[:,2]
    assert np.all(co>0.) and np.all(si>=0.)
    # A negative result proves the axial projections are disjoint.
    # A nonnegative result never asserts an active contact.
    thread=D+shell_z+(nut_z+.5-setback)*co+nut_r*si
    body=D+envelope*si;nut=body-(front+setback)*co
    return thread,body,nut
def last_test(mask):
    ids=np.flatnonzero(mask)
    return int(ids[-1]) if len(ids)else -1
def clock(y,hz,tback,thread):
    end=last_test(thread>=0.)+1  # first definitely disjoint end pose
    force=last_test(y[:,6]>0.)
    assert 0<end<len(y)-1 and force>=tback and np.all(y[end+1:,6]==0.)
    return dict(first_disjoint_step_zero=end,thread_safe_end_s=y[end,0],
        guaranteed_angle_deg=float(np.degrees(y[tback-1,3]-y[end,3])),
        last_loaded_step_zero=force,last_loaded_end_s=y[force,0],
        last_loaded_angle_deg=float(np.degrees(y[tback-1,3]-y[force,3])),
        upper_after_mm=float(np.max(thread[end:])),remaining_positive_force_steps=int(np.sum(y[end+1:,6]>0.)))
def inspect(src,results,raw,out,rate):
    meta=read(src/'model_provenance.json');z=Model.from_build(meta);k=z.variant
    assert meta['source_nq']==30 and meta['prestep_axial']['closing_friction']
    file=results/(k+'_free_'+str(rate)+'.json');fixture=read(file)
    assert fixture['source_sha']==sha(src/'model_provenance.json')and fixture['cycle_ok']
    for name,digest in fixture['probe'].items():assert sha(here/name)==digest,name
    for name,digest in fixture['mechanics'].items():assert sha(src/name)==digest,name
    R=z.S['ring_out'];front=z.S['ring_front']
    assert R>=max(z.S['Roverkey'],z.S['Rguide'],19.335)and z.half==.5 and front>1.
    path=src/'finish/socket.bin';hull=limits(path)
    original=np.load(raw/(file.stem+'.npy'),mmap_mode='r',allow_pickle=False)
    n=len(original);assert as_sha(original)==fixture['record_sha']
    T,t,u=plan(fixture['rate_rad_s'],fixture['stiffness_Nm_rad']*1000,fixture['damping_Nms_rad']*1000,
        fixture['travel_rad'],fixture['force_N'])
    assert as_sha(u)==fixture['input_sha256']
    run,code=compile_trial(src,R,front)
    m=bench(src,False);m.opt.timestep=1./rate;d=mj.MjData(m)
    d.qpos[-2:]=[z.half,u[0,4]];d.qpos[2]=-fixture['start_depth_mm']
    tmid=(np.arange(round(t[-1]*rate))+.5)/rate
    cmd=np.column_stack([np.interp(tmid,t,column)for column in u.T])
    result=np.zeros((len(cmd),42));err=ct.create_string_buffer(256)
    warnings=[];prior=mj.get_mju_user_warning();mj.set_mju_user_warning(warnings.append)
    print(k,'reference',n,'of',len(cmd),code,flush=True)
    try:nsteps=run(m._address,d._address,os.fsencode(path),len(cmd),cmd.ctypes.data,result.ctypes.data,err)
    finally:mj.set_mju_user_warning(prior)
    assert not err.value and not warnings and nsteps>=n,(err.value,warnings,nsteps,n)
    y=result[:nsteps]
    assert np.isfinite(y).all()
    assert as_sha(y[:n,:40])==as_sha(original),('nonidentical prefix',np.argwhere(y[:n,:40]!=original)[:3])
    off=round(fixture['last_possible_thread_s']*rate)
    rev=round(fixture['reverse_start_s']*rate)
    a,b,c=envelopes(y,hull,R,front)
    hold=(y[:,0]>=T+.37)&(y[:,0]<=T+.60)
    assert hold.any() and np.all(y[:,40]<=y[:,8])
    score=clock(y,rate,rev,a)
    final=(b[-1]<0. and c[-1]<0. and y[-1,41]==0. and y[-1,40]==y[-1,8]==0.)
    out.mkdir(parents=True,exist_ok=True)
    dst=out/(file.stem+'.csv')
    contact_end=last_test(y[:,41]>0.)
    keep=np.unique(np.r_[np.flatnonzero(hold)[[0,-1]],off-1,off,score['last_loaded_step_zero'],score['first_disjoint_step_zero'],contact_end,np.arange(n-1,nsteps)])
    assert np.min(keep)>=0
    np.savetxt(dst,np.column_stack([keep,y[keep][:,[0,1,2,18,6,7,8,40,41]],a[keep],b[keep],c[keep]]),
       header='index_zero,end_s,D_mm,setback_mm,tilt_rad,thread_N,stop_N,candidates,loaded_pairs,shell_normal_N,thread_upper_mm,body_upper_mm,ring_upper_mm',
       comments='',delimiter=',',fmt='%.16g')
    rec=dict(model=k,hz=rate,report=sha(file),source=fixture['source_sha'],code=sha(Path(__file__)),
       instrument=code,reference_record=fixture['record_sha'],command=as_sha(u),all_record=as_sha(y),unchanged_rows=n,
       steps=nsteps,extra=nsteps-n,additional_ms=1000.*(nsteps-n)/rate,cycle_ok_original=fixture['cycle_ok'],
       reference_unchanged=True,geometry=hull,max_radius_mm=R,ring_front_mm=front,thread=score,
       after_nominal_loaded_steps=int(np.count_nonzero(y[off:,6]>0.)),after_nominal_N=float(y[off:,6].max()),
       candidate_min=int(y[hold,8].min()),loaded_min=int(y[hold,40].min()),different_pair_steps=int(np.sum(y[:,40]!=y[:,8])),
       hold_steps=int(hold.sum()),hold_start_end_s=[y[hold,0][0],y[hold,0][-1]],hold_shoulder_N=y[hold,7].min(),
       hold_thread_N=y[hold,6].min(),required_pairs=z.npairs,actual_hold=bool(y[hold,6].min()>0. and y[hold,7].min()>0. and np.all(y[hold,40]==z.npairs)),
       axial_upper_at_center_mm=float(max(b[n-1],c[n-1])),axial_upper_at_exit_mm=float(max(b[-1],c[-1])),max_tilt_deg=float(np.rad2deg(y[:,18].max())),
       last_nonzero_end_s=y[contact_end,0],final_s=y[-1,0],last_force_N=y[-1,41],fully_separated=bool(final),
       release_to_exit_deg=float(np.degrees(y[rev-1,3]-y[-1,3])),time_basis='force during preceding step; position at end of step',evidence=sha(dst),rescored=False)
    q=dst.with_suffix('.part')
    q.write_text(json.dumps(rec,allow_nan=False,indent=1,ensure_ascii=False)+'\n');q.replace(dst.with_suffix('.json'))
    print(k,rate,n,nsteps,rec['actual_hold'],rec['fully_separated'],rec['axial_upper_at_exit_mm'],rec['different_pair_steps'],flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('verification requires assertions')
    arg=argparse.ArgumentParser(description=__doc__)
    for x in ['src','results','raw','out']:arg.add_argument(x,type=Path)
    arg.add_argument('--hz',type=int,default=7680)
    args=arg.parse_args();inspect(args.src,args.results,args.raw,args.out,args.hz)
