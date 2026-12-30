"""Hold all motor and cable commands fixed through the TE edge event.
Re-use the *same* checkpoint for each branch. Only the reference collision
geometry is modified, exclusively in a temporary model. Not a controller run.
"""
from pathlib import Path
import os,sys,csv,numpy as np,mujoco as mj,shutil,json,argparse,tempfile,subprocess as sp
from 短窗复核 import compile_window,read,digest,metrics,base
from 槽口圆弧 import create
V=base/'验证/压力'
def arrays(m):
    return {k:getattr(m,k)for k in dir(m)if isinstance(getattr(m,k),np.ndarray)}
def variant(build,trial,tmp,r):
    # Recompile to obtain the new convex hull, its BVH, local coordinates,
    # and quaternion. Check every other array against the saved live model.
    src=tmp/'model'
    create(build,src,float(r),trial,V)
    ref=mj.MjModel.from_binary_path(str(trial/'start/live.mjb'))
    m=mj.MjModel.from_xml_path(str(src/'data/grasp.xml'))
    for k in ('actuator_biasprm','actuator_gainprm','eq_data','geom_friction','geom_solimp','geom_solref'):
        getattr(m,k)[:]=getattr(ref,k)
    old=arrays(ref);new=arrays(m)
    allowed={'m3_grip_'+str(i)for i in range(13,28,2)}
    for key in old:
        if key.startswith(('bvh_','mesh_'))or key=='_sizes':continue
        if np.array_equal(old[key],new[key]):continue
        assert key in ('geom_aabb','geom_pos','geom_quat','geom_rbound','geom_size'),key
        ix=np.flatnonzero((old[key]!=new[key]).reshape(m.ngeom,-1).any(1))
        assert all(m.geom(int(i)).name in allowed for i in ix)
    for i in range(m.nmesh):
        def vertices(m):
            start=m.mesh_vertadr[i];return m.mesh_vert[start:start+m.mesh_vertnum[i]]
        same=np.array_equal(vertices(ref),vertices(m))
        assert same==(ref.mesh(i).name not in allowed),ref.mesh(i).name
    for k in dir(ref.opt):
        if k.startswith('_')or callable(getattr(ref.opt,k)):continue
        assert np.array_equal(getattr(ref.opt,k),getattr(m.opt,k)),k
    d=tmp/'local'
    for relative in ['start/arm.mjb','start/carry.npz','finish/request.json','finish/trajectory.csv.at_96']:
        (d/relative).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(trial/relative,d/relative)
    mj.mj_saveModel(m,str(d/'start/live.mjb'),None)
    return d,read(src/'model_provenance.json')['edge_sensitivity']
def run(build,trial,scratch,radii,hzlist,out):
    assert trial.name=='TE_2042_edge'and read(build/'model_provenance.json')['target']=='TE'
    meter=trial.with_name(trial.name+'-meter')
    stream=meter/'2.f64';doc=read(meter/'summary.json')
    assert digest(stream)==doc['stages']['finish']['file_sha256']
    original=np.memmap(stream,mode='r',dtype='<f8').reshape(-1,22)
    phase=np.genfromtxt(trial/'finish/phases.csv',delimiter=',',names=True)[96]
    t0=phase['t0'];t1=t0+phase['duration'];hz=7680
    q=original[(original[:,0]>t0+.3/hz)&(original[:,0]<=t1+.3/hz)]
    j=int(q[:,10].argmax());assert q[j,10]==np.max(original[:,4::6])
    win=round(hz*.025);first=j-win;end=j+win+1
    assert first>=0 and end<=len(q)
    part=q[first:end]
    with tempfile.TemporaryDirectory(dir=scratch)as tmp:
        work=Path(tmp);so=compile_window(build,work)
        def examine(folder,radius,level):
            path=work/f'probe_{radius}_{level}';path.mkdir()
            env=dict(os.environ,SAMPLE_STEPS=str(len(q)),J35_REPLAY_END='96',SAMPLE_DIR=str(work),
                     SAMPLE_FIRST=str(first),SAMPLE_END=str(end),SAMPLE_SCALE=str(level))
            for k in ('J35_COMPARE_MOTOR','J35_WINDOW_THREAD'):env.pop(k,None)
            sp.run([sys.executable,'-Bu',str(base/'程序/短窗复核.py'),'--internal',str(build),str(folder),str(path),
                 '96','4',str(so)],env=env,cwd=build,check=True)
            meta=read(path/'run.json');assert not meta['warnings'],meta
            # Ending the controller on the recorded phase 96 and omitting
            # the remaining actions yields its original exhausted flag.
            if meta['code']:assert level==0 and meta['decision']=='rotation exhausted',meta
            x=np.fromfile(path/'2.f64',dtype='<f8').reshape(-1,22)
            assert np.isfinite(x).all()
            if level==0:
                assert np.array_equal(x,q)
                return
            if level==1 and not radius:assert np.array_equal(x,part)
            assert len(x)==len(part)*level and np.max(abs(x[level-1::level,0]-part[:,0]))<1.e-7
            return x
        examine(trial,0,0)
        command=digest(work/'actions');state=digest(work/'event')
        proof=dict(trial=trial.name,status_sha256=doc['evidence_sha'],force_sha256=digest(stream),action=96,
             extraction_flag=read(work/'probe_0_0/run.json')['decision'],commands=command,checkpoint=state,begin_s=part[0,0]-1/hz,end_s=part[-1,0],target_count=len(part),
             scope='Same saved state, controls and clock at each resolution. Unknown manufactured edge radius. No force limit inferred.',
             variants=[],samples=[])
        out.mkdir(exist_ok=True,parents=True)
        for radius in radii:
            with tempfile.TemporaryDirectory(dir=work)as tmp:
                subject=trial
                if radius:
                    subject,meta=variant(build,trial,Path(tmp),radius)
                    proof['variants'].append(meta)
                for level in hzlist:
                    y=examine(subject,radius,level);m=metrics(y,hz*level)
                    assert digest(work/'actions')==command and digest(work/'event')==state
                    item=dict(radius_um=radius,hz=hz*level,steps=len(y),v_sha=digest(work/f'probe_{radius}_{level}/2.f64'),
                         F1_N=m['normal'][0],F2_N=m['normal'][1],F3_N=m['normal'][2],F2_5ms_N=m['mean_5ms_N'][1],
                         F2_impulse_Ns=m['impulse_Ns'][1],F2_time_s=m['time_s'][1])
                    proof['samples'].append(item)
                    print(radius,level,round(item['F2_N'],3),round(item['F2_5ms_N'],3),round(item['F2_impulse_Ns'],4),flush=True)
        with (out/'同指令棱边.csv').open('w',encoding='utf-8-sig')as f:
            writer=csv.DictWriter(f,fieldnames=list(proof['samples'][0]),lineterminator='\n')
            writer.writeheader();writer.writerows(proof['samples'])
        (out/'同指令棱边.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path);ap.add_argument('trial',type=Path)
    ap.add_argument('--radii',type=int,nargs='+',default=[0,25,50,100,200])
    ap.add_argument('--levels',type=int,nargs='+',default=[1,2,8,16])
    ap.add_argument('--scratch',type=Path);ap.add_argument('--out',type=Path,default=V/'槽口')
    a=ap.parse_args();run(a.model.resolve(),a.trial.resolve(),a.scratch,a.radii,a.levels,a.out)
