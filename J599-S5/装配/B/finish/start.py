"""Carry the same dynamical state through the keyway. No truth enters the control law."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np,mujoco as mj,run,profiles
from dataclasses import asdict
from branch.ready import check,save
from twin.dynamics import execute
from types import SimpleNamespace

def begin(source,folder,goal=6.,profile=profiles.GLIDE,rule='window'):
    import tempfile
    folder.mkdir(exist_ok=True,parents=True)
    key=check(source)
    meta,_=run.verify_prefix(source)
    opt=dict(goal=goal,methods=[rule],geometry='native',fault='none',xy=False,trace=True,tuning=profile)
    job=run.recipe(rule,goal,profile,meta["request"]["cell"],meta["observations"]["plan_roll_deg"])
    print('申请半宽',job['requested_arc'],'可用方向范围',job['shift']-job['arc'],job['shift']+job['arc'],'线束扭转设定',job['cable_turn_deg'],flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        (p/'pickup').symlink_to(source.resolve(),target_is_directory=True)
        screen,z=run.preparation(p,meta,job,opt,[0.,0.],meta['status'])
        if z is None:
            save(folder/'screen.json',dict(prefix=key,job=job,report=screen))
            return dict(reason=screen['result'],screen=screen)
        t,E,case,S=z
        e=execute(t,E,case,folder/'entry.csv')
    run.packets.collect(folder,e)
    run.evidence.compress(folder,case.log)
    np.save(folder/'poses.npy',t.entry[case.policy])
    s=mj.mjtState.mjSTATE_INTEGRATION
    def take(m,d,name):
        a=np.zeros(mj.mj_stateSize(m,s));mj.mj_getState(m,d,a,s)
        mj.mj_saveModel(m,str(folder/(name+'.mjb')),None)
        return a
    states=take(t.m,t.d,'live')
    angles=take(t.mk,t.twin,'arm')
    line=','.join(map(str,asdict(case).values()))
    np.savez(folder/'carry.npz',live=states,arm=angles,line=line,wire=t.wire,estimate=E)
    (folder/'start.json').write_text(json.dumps(dict(prefix=key,job=job,options=opt,log=e,case=asdict(case)),indent=2,default=lambda a:a.item()))
    print('寻键段',e['reason'],'  模拟时刻 %.1f 秒，事后量得深度 %.2f mm'%(t.d.time,e['end_depth']),flush=True)
    return e
