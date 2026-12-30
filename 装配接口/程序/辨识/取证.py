"""Re-use the registered L post-processing on raw, complete trajectories.
The original tools are never written. Recalibrate two *audit* coordinates
to the new plug's CAD centre of mass and cable mount respectively.
"""
from pathlib import Path
import os,sys,argparse,tempfile,json,hashlib,gc,traceback,math,subprocess as sp,shutil
import numpy as np,mujoco as mj
from 整程 import read,sha,compare_input,setup,base
def dump(f,a):
    f.parent.mkdir(exist_ok=True,parents=True)
    def helper(o):
        if isinstance(o,(np.ndarray,np.generic)):return o.tolist()
        raise TypeError(type(o))
    f.write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=1,default=helper)+'\n')
def match(m,b):
    m=m.resolve(strict=True)
    assert b['source_nq']==30 and b['control_unchanged']and 'mount_geometry'in b
    sys.path[:0]=[str(m),str(m/'finish'),str(m/'physics')]
    import loom_clear,build_surface
    from twin import clearance as cc
    assert Path(cc.__file__).resolve()==m/'twin/clearance.py'
    a=mj.MjModel.from_xml_path(str(m/'data/grasp.xml'))
    body=a.body('instrumented_tool')
    return np.array(body.ipos),float(body.mass[0]),loom_clear.positions,build_surface.prepare
def join(project,model,trial,dest,skipwire=False):
    M=read(model/'model_provenance.json')
    tag=trial.name;meter=trial.with_name(tag+'-meter');payload=read(meter/'registration.json')
    d=setup(project,model,payload['variant'],payload['code'])
    assert d==payload
    paired=compare_input(project,model,trial,d)
    assert paired==read(meter/'paired.json')
    return extract(project,model,trial,dest,skipwire,d,paired)
def extract(project,model,trial,dest,skipwire,d,paired):
    """Read the artifacts after the caller has checked the study registration."""
    M=read(model/'model_provenance.json')
    tag=trial.name;meter=trial.with_name(tag+'-meter')
    assert paired['tag']==tag and paired['current_input']==sha(trial/'input.json')
    assert d['model']==paired['model']==sha(model/'model_provenance.json')
    assert d['controller']==sha(model/'control/load_guard.hpp')
    assert d['sequence']==sha(model/'finish/continuous.cpp')
    assert d['evaluator']==sha(model/'finish/evaluate.py')
    assert sha(trial/'result.json')==read(meter/'summary.json')['evidence_sha']
    dest.mkdir(exist_ok=True,parents=True)
    device=read(trial/'harness.json');assert device['name']=='assist'and device['radius_mm']==3.5
    # The registered archive writer needs the same kinematic transforms as the live hand.
    center,body_mass,positions,prepare=match(model,M)
    tools=project/'工具';sys.path.insert(0,str(tools))
    import 批次
    assert 批次.H.resolve()==project
    arm=M['mount_geometry']['lever_mm']
    # These two post-readers were originally keyed to M2. Copy only in RAM
    # to a new scratch directory, preserving their two numerical tests.
    with tempfile.TemporaryDirectory()as temp:
        src=Path(temp);audit={}
        for f,a,b in [('手线距离.py','+31.0134*t[:,21,:3,2]',f'+{arm}*t[:,21,:3,2]'),
                     ('轨道核验.py','[-.007630388608959038,.003191473979313741,21.42458036541939]',str(center.tolist()))]:
            seq=(tools/f).read_text();assert seq.count(a)==1,(f,a)
            (src/f).write_text(seq.replace(a,b))
            audit[f]=dict(original=sha(tools/f),interface_matched=sha(src/f))
        sys.path.insert(0,temp)
        import 手线距离 as hand
        sys.path.insert(0,temp)
        import 轨道核验 as orbit
        import 记录 as vx,全速载荷 as load,负荷界限 as stats
        from 载荷账本 import clean
        assert Path(hand.__file__).resolve()==src/'手线距离.py' and Path(orbit.__file__).resolve()==src/'轨道核验.py'
        assert Path(vx.__file__).resolve()==tools/'记录.py'
        for name in ('全速载荷.py','负荷界限.py','记录.py','地面核验.py','载荷账本.py','批次.py'):
            audit[name]=dict(original=sha(tools/name))
        assert sha(project/'L/data/transducers.json')==sha(model/'data/transducers.json')
        summary=read(trial/'result.json')
        head=read(trial/'pickup/prefix.json')
        assert head['request']['gravity']==(0. if d['lab']=='轨道'else -9.81)
        w,wire=positions(trial);lengths=np.linalg.norm(np.diff(wire,axis=1),axis=2)
        tick=w[:,0]
        measured=hand.sample(trial,tick)
        from scipy.spatial.transform import Rotation
        R=Rotation.from_quat(measured[:,[26,27,28,25]]).as_matrix()
        z=measured[:,22:25]+arm*R[:,:,2]
        error=np.linalg.norm(z-w[:,228:231],axis=1)
        assert error.max()<1.e-6
        cable=dict(clock_hz=240,frames=len(w),cores=device['core_count'],nodes=wire.shape[1],wire_record=sha(trial/'harness.f64'),
           min_length_mm=lengths.sum(1).min(),max_length_mm=lengths.sum(1).max(),
           max_element_error_mm=np.max(abs(lengths-np.r_[np.full(12,12.5),np.full(20,20.)])),
           max_root_error_mm=error.max(),mount_mm=arm,origin_shift_mm=np.max(np.linalg.norm(wire[:,0]-z,axis=1)),
           force_peak_N=np.max(np.linalg.norm(w[:,10:13],axis=1)),moment_peak_Nm=np.max(np.linalg.norm(w[:,13:16],axis=1)),
           wire_hand_log=sha(trial/'cable_hand.f64'),wire_hand_bytes=(trial/'cable_hand.f64').stat().st_size)
        assert cable['max_element_error_mm']<1.e-7 and cable['nodes']==33
        del R,z,measured,lengths
        orbital=(trial/'orbit.json').is_file();assert orbital==(d['lab']=='轨道')
        diagnostic=None
        if orbital:
            x=np.memmap(trial/'orbit.f64',mode='r',dtype='d').reshape(-1,42)
            assert np.max(abs(x[:,39]-body_mass))<1.e-12
            diagnostic=orbit.tracker(trial)
            diagnostic['组']=d['lab'];diagnostic['工况']=d['case']
            dump(dest/'轨道核验.json',diagnostic)
        dump(dest/'线束.json',cable)
        print(tag,'wire',cable['frames'],cable['max_root_error_mm'],'orbit',orbital,flush=True)
        # Use the actual L phase labels, force windows, unfiltered resultants,
        # transmission limits and the same 24 Hz display format.
        vx.convert(trial,dest)
        n0,n,intervals=load.tables(trial)
        stages=read(dest/'分段.json')
        assert n==stages['总步']==read(meter/'summary.json')['measured_steps']
        with np.load(dest/'姿态.npz',allow_pickle=False)as snapshots:
            assert snapshots['wire'].shape[:2]==(33,3)and len(snapshots['labels'])==26
            frame=snapshots['seconds'];idx=np.rint(frame*240.).astype(int)
            # Integration substeps are recorded in SI time; timestamps may
            # differ from 240 Hz by one initial step near a phase boundary.
            assert np.array_equal(frame,w[idx,0])
            assert np.max(abs(wire[idx]-snapshots['wire'].transpose(2,0,1)))<.0001
            nframes=len(idx)
        from 受力分解 import force_fixture
        fixture=force_fixture(trial,dest,n0,n,intervals)
        dump(dest/'固定侧.json',clean(fixture))
        if (trial/'finish/trajectory.csv.guard').is_file()and (trial/'finish/trajectory.csv.guard').stat().st_size:
            g=np.memmap(trial/'finish/trajectory.csv.guard',mode='r',dtype='d').reshape(-1,78)
            clk=np.memmap(trial/'finish/trajectory.csv.ticks',mode='r',dtype='d').reshape(-1,29)
            assert len(g)==len(clk)
            events=[dict(绝对秒=float(clk[i,1]),触发码=int(g[i,71]),报警物理步=int(g[i,0]))for i in np.flatnonzero(g[:,71]>0.)]
            dump(dest/'报警.json',events)
        raw=load.run(trial,'L');dump(dest/'力矩.json',clean(raw));del raw;gc.collect()
        table=stats.summarize(trial,'L');dump(dest/'载荷限值.json',clean(table))
        data=np.memmap(trial/'digits.f32',mode='r',dtype='<f4').reshape(-1,24)
        axes=np.linalg.norm(data[:,15:].astype(float).reshape(-1,3,3),axis=2)[:,::-1]
        peaks=axes.max(0)
        assert np.max(abs(peaks-table['全程']['峰N']))<1.e-9
        peak_i,peak_j=np.unravel_index(axes.argmax(),axes.shape)
        def at(i):return min(n0,i)/1920.+max(0,i-n0)/7680.
        def label(i):return next(a for a,b,c,*_ in intervals if b<=i<c)
        loc=dict(手指='F'+str(peak_j+1),峰值=float(peaks[peak_j]),秒=at(int(peak_i)+1),步=int(peak_i),
                 阶段=label(peak_i),三指同刻N=axes[peak_i].tolist(),法向同刻N=data[peak_i,:3][::-1].tolist())
        dump(dest/'峰值定位.json',dict(峰值事件={'对连接器合力N':loc}))
        del axes, data
        rawcheck=read(meter/'summary.json');assert n==rawcheck['measured_steps']
        independent=np.max([r['detail']['resultant_N']['max']for r in rawcheck['stages'].values()],axis=0)[::-1]
        assert np.allclose(independent,peaks,rtol=1.e-6,atol=1.e-6),(tag,independent,peaks)
        print(tag,n,nframes,summary['outcome'],loc,flush=True)
        if not skipwire:
            Lib=hand.build(src)
            geo=prepare(model)
            report=hand.query(trial,Lib,geo)
            dump(dest/'手线.json',report)
        receipt=dict(**paired,raw_steps=n,early=n0,late=n-n0,display_frames=nframes,cable=cable,
           controller=d['controller'],registered=d['registration'],active_pairs=d['connectors'],code=d['code'],variant=d['variant'],
           lab=d['lab'],quality=d['quality'],case=d['case'],model_sha=d['model'],original_audits=audit,score=summary['outcome'],
           reason=summary.get('reason'),trial_result=sha(trial/'result.json'),trial_manifest=sha(trial/'manifest.json'),
           original_prefix=sha(trial/'pickup/prefix.json'),kit_peaks_N=peaks.tolist(),independent_N=independent.tolist(),
           max_replay_diff_N=float(np.max(abs(peaks-independent))),fields_matched=True,script=sha(Path(__file__)))
        for f in ('input.json','result.json','wire_contact.json','harness.json','orbit.json','clearance.json','early.json','start/start.json',
                'pickup/parameters.json','pickup/prefix.json','pickup/history.csv','finish/trajectory.csv.forces','finish/trajectory.csv.qualification',
                'finish/trajectory.csv.reserve','finish/phases.csv','finish/end.json','finish/request.json','finish/trajectory.csv','finish/carry.npz'):
            if (trial/f).is_file():
                doc=dest/f;doc.parent.mkdir(exist_ok=True,parents=True)
                if not doc.exists():shutil.copyfile(trial/f,doc)
                assert sha(doc)==sha(trial/f)
        dump(dest/'取证.json',receipt)
        print('complete',trial.name,flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks require assertions')
    x=argparse.ArgumentParser(description=__doc__)
    for p in ('project','model','trial','out'):x.add_argument(p,type=Path)
    x.add_argument('--skipwire',action='store_true',help='Does not count as an accepted archive')
    u=x.parse_args();join(u.project.resolve(),u.model.resolve(),u.trial.resolve(),u.out.resolve(),u.skipwire)
