"""Offline camera screen at actual unladen observations. Candidate images
are diagnostics only. The fixed-depth channel and original veto are
replayed, with no estimated replacement image installed into any rollout.
"""
from 外环离线观测 import *
from 接触扇区 import get

def named(which):
    return {
      'wide':('P60','C_L09','同抓/phase_grid/settled_share/C_L09_208_213',213),
      'follow':('P60','C_L09','同抓/phase_grid/confirmed_seal/C_L09_208_228',228),
      'first':('P55','C_L05','同抓/seal_mode+phase_grid/coherent_rate/C_L05_208_213',213),
      'other':('P59','C_L17','同抓/seal_mode+full_sector+phase_grid/flank_normal/C_L17_223_228',228),
      'lab':('P62','C_L01',None,198),
      'orbit':('P62','C_L03',None,198)
    }[which]

def inspect_one(which,offsets):
    v,t,k,act=named(which)
    p,meter,out=paths(v,t);model=cmodel(v);args=load(v)
    sys.path.insert(0,str(model/'finish'))
    from twin import proof,harness
    from 后环测高 import measure
    from 视觉止口 import assess
    from 双侧余隙 import test
    from 光学接口 import planner
    os.environ['J35_REPLAY_DISPLAY']=str(W/'交付件/校正双环境/回放数据')
    rig=mj.MjModel.from_binary_path(str(p/'start/live.mjb'))
    folder=(D/v/k/'记录') if k else p/'finish'
    cam=folder/'camera' if k else meter/'camera'
    stem='trace.csv' if k else 'trajectory.csv'
    images=cam/f'exposure_{act}.npz';empty=img(p/'pickup/depth.npz','fixture')
    reading=next(x for x in map(json.loads,(cam/'optics.jsonl').read_text().splitlines())if x['read']==act)
    plan=next(x for x in map(json.loads,(cam/'view_plan.jsonl').read_text().splitlines())if x['action']==act)
    profile=reading['profile'];clk=reading['clock']
    call,signal,tag=renderer(rig,p,D/'视野核对')
    n,data,y=state(rig,folder/(stem+'.at_'+str(act-5)))
    assert n==act-5
    if k:
        pose=get(v,folder/(stem+'.poses'),31)
        line=get(v,folder/'loom.f64',240)
        senses=get(v,folder/(stem+'.sensing'),14)
    else:
        from 封存 import sample
        pose=sample(v,t,'主试/finish/trajectory.csv.poses',31)
        line=sample(v,t,'主试/harness.f64',240)
        senses=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
    row=int(np.argmin(abs(pose[:,0]-clk)));wire=int(np.argmin(abs(line[:,0]-clk)))
    assert abs(pose[row,0]-clk)<.51/7680 and abs(line[wire,0]-clk)<1./240.
    data.qpos[:]=pose[row,1:];mj.mj_kinematics(rig,data)
    # The harness log stores the centreline and the first material
    # director at 240 Hz. Reconstruct an orthonormal frame per edge.
    x=line[wire,32:131].reshape(33,3)
    third=np.diff(x,axis=0);third/=np.linalg.norm(third,axis=1)[:,None]
    first=line[wire,132:228].reshape(32,3)
    second=np.cross(third,first);T=np.stack([first,second,third],axis=2)
    assert np.allclose(np.linalg.det(T),1,rtol=0,atol=1e-9)
    y[96:1120].reshape(32,32)[:,:9]=T.reshape(32,9)
    y[44:47]=x[0]*.001
    y[11:20]=data.body('instrumented_tool').xmat
    assert np.max(abs(harness.nodes(y)-x))<1e-6
    planq=np.asarray(plan['encoded']);delta=plan['change_rad']
    saved={a:img(images,a)for a in ('wrist','fixed')}
    assert assess(empty,saved,*args[:2],profile,signal)==reading['evidence']
    def scores(views):
        t0=time.perf_counter()
        val=assess(empty,views,*args[:2],profile,signal);tm=time.perf_counter()-t0
        diag={};fit=measure(empty,views['fixed'],args[0],profile[0],args[1],diag)
        return dict(status=val,compatible=test(val,signal[1])[-1],counts=diag.get('inlier_counts',[]),
            sectors=sum(i>=4 for i in diag.get('inlier_counts',[])),reason=fit['why'],analysis_s=tm)
    actual=scores(saved);original=data.qpos.copy()
    quality=planner(empty,profile)
    command=senses[senses[:,1]==act];enc0=command[-1,5];center=command[0,10]-np.degrees(delta)
    reference=command[-1,10]-center
    assert abs(reference)<.05 or plan['selection']==0
    print(which,'original',np.round([center,reference,enc0],4),actual['sectors'],actual['counts'],flush=True)
    rows=[]
    addr=lambda u:u.ctypes.data_as(ct.POINTER(ct.c_double))
    for turn in offsets:
        # A relative wrist rotation in the opening, expressed with the
        # same sign as the command. No change to the held connector.
        q=original.copy();q[6]-=np.radians(turn-reference)
        pair=call(addr(q),addr(data.mocap_pos),addr(data.mocap_quat),addr(y),act,clk)
        a=scores(pair)
        calc=quality(planq,delta-np.radians(turn))[2]
        score=dict(offset=turn,modelled=calc,**a)
        if abs(turn-reference)<1.e-6:
            score['images_match_fraction']={i:float(np.mean(np.isclose(saved[i][0],pair[i][0],equal_nan=True,rtol=0,atol=1.e-5)))for i in pair}
        rows.append(score)
        print(which,round(turn,4),calc,a['sectors'],a['compatible'],a['counts'],score.get('images_match_fraction',''),flush=True)
    src=O/'视觉落指/另选视角'
    write(src/(which+'.json'),dict(case=t,v=v,slot=act,sample=sha(images),reader=sha(Path(__file__)),
        time_error_s=abs(line[wire,0]-clk),selected=reference,center=center,original=actual,prediction=plan,
        original_veto=reading['compatible'],offline=True,grade=False,rows=rows))

if __name__=='__main__':
    assert __debug__
    inspect_one(sys.argv[1],list(map(float,sys.argv[2:])))
