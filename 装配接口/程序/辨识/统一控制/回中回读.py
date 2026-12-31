"""Verify identical checkpoints and actuator traces up to the view change.
No later decision is simulated. Only the next-observation request is read."""
from pathlib import Path
import sys,math,json
import numpy as np
from 比对实参 import sha,read,report,write
from 同握验算 import digest
from 指令与驱动 import raw,table
from 开手回中 import paths,arms
from 降载对照 import streams
def check(U,v,tag):
    p,m,home,reg=paths(U,v,tag);config=read(reg);at=config['station'];op=config['observe']
    assert sha(Path(__file__).with_name('开手回中.py'))==config['driver']
    assert sha(p/'manifest.json')==config['reference'] and all(sha(p/k)==h for k,h in config['station_files'].items())
    assert config['physical']==sha(report/v/'地面/整程'/(tag+'.json'))
    meter=p.with_name(tag+'-meter')
    a=table(p/'finish/trajectory.csv.forces');head=round(float(a[0]['t0'])*1920)
    start=sum(int(i['steps'])for i in a if 0<=int(i['index'])<at)
    move=sum(int(i['steps'])for i in a if at<=int(i['index'])<op)
    req=read(p/'finish/request.json');step0=move+round(req['actions'][op][1]*7680)
    total=sum(int(i['steps'])for i in a if at<=int(i['index'])<=op)
    expected=total+round(config['duration']*7680)
    reference={};results={};dirs=[home/n/'记录'for n in arms]
    for name,source,w,d in streams:
        long=p/source if '/'in source else meter/source;off=head if name=='bearing.f64'else 0
        base=raw(long,w);ref=base[off+start//d:off+(start+step0)//d]
        old,current=[raw(arm/name,w)for arm in dirs]
        assert len(ref)>0 and digest(old[:len(ref)])==digest(ref)==digest(current[:len(ref)]),name
        originally=base[off+start//d:off+(start+total)//d]
        # The equal-time wait should match even after the original exposure.
        # Camera feedback affects no active command before the next action.
        before,after=old[:len(originally)],current[:len(originally)]
        n=min(len(old),len(current));changed=np.flatnonzero(np.any(old[:n].view('<u8')!=current[:n].view('<u8'),axis=1))
        reference[name]=dict(start=off+start//d,samples=len(ref),sha=digest(ref),old_total=len(originally),wait_total_same=digest(before)==digest(originally),
            first_different_sample_zero=int(changed[0]) if len(changed) else None,wait=sha(dirs[0]/name),center=sha(dirs[1]/name))
    for method,s in zip(arms,dirs):
        assert sha(s.parent/'build.json')==config['models'][method]['build']
        assert not read(s/'run.json')['warnings']
        cs=table(s/'trace.csv.forces');assert [int(r['index'])for r in cs]==list(range(at,op+1))
        assert sum(int(r['steps'])for r in cs)==expected
        assert cs[-1]['act']=='3'and int(cs[-1]['steps'])==expected-move
        g=raw(s/'trace.csv.guard',78);ar=raw(s/'2.f64',22);F=raw(s/'thread.f64',18);scan=raw(s/'trace.csv.sensing',14)
        assert len(ar)==len(F)==expected
        open_view=ar[move:];pose=raw(s/'trace.csv.poses',31)[move:]
        sampled=scan[scan[:,1]==op];C=F[move:];pulses=table(s/'trace.csv.reserve')
        assert len(pulses)==1 and pulses==[i for i in table(p/'finish/trajectory.csv.reserve')if int(i['turn'])==at]
        r,=table(s/'trace.csv.regrasp');check,=table(s/'trace.csv.qualification');next0,=table(s/'trace.csv.gap')
        obs,=[json.loads(x)for x in (s/'camera/optics.jsonl').read_text().splitlines()]
        assert obs['read']==op and abs(float(cs[-1]['t1'])-obs['clock']-.5)<1.e-6
        assert r['views']==str(int(obs['compatible']))and r['repeat']=='1'and r['work']=='0'and r['release']=='0'
        assert not table(s/'trace.csv.events')and int((g[:,70]>0).sum())==0
        cable=raw(s/'loom.f64',240);cw=cable[cable[:,0]>=float(cs[-1]['t0'])]
        results[method]=dict(actions=[at,op],steps=expected,opening_s=float(cs[-1]['t1'])-float(cs[-1]['t0']),
            program=sha(s/'receipt.json'),frame=sha(s/f'camera/exposure_{op}.npz'),
            wrist_deg=float(sampled[-1,5]-sampled[0,5]),command_deg=float(sampled[-1,10]-sampled[0,10]),
            joint7_deg=float(np.rad2deg(pose[-1,7]-pose[0,7])),encoder_end_deg=float(sampled[-1,5]),
            hand_steps=int(cs[-1]['hand_contact_steps']),max_finger_N=float(open_view[:,[7,13,19]].max()),
            hand_flange_steps=int(np.count_nonzero(np.any(open_view[:,[9,15,21]]>0,axis=1))),
            hand_wire_bytes=(s/'cable_hand.f64').stat().st_size,opening_wire_contact_N=float(cw[:,239].max()),
            min_stop_N=float(C[:,10].min()),min_thread_N=float(C[:,9].min()),end_depth_mm=float(C[-1,16]),
            guard_events=table(s/'trace.csv.events'),regrasp=r,gap=next0,criterion=check,
            views=obs['evidence']['readings'],compatible=obs['compatible'],exposure_s=obs['clock'])
        print(method,results[method]['wrist_deg'],r,next0,results[method]['views']['fixed'])
    assert abs(results['center']['exposure_s']-results['wait']['exposure_s'])<1.e-7
    assert all(r['wait_total_same']for r in reference.values())
    print('prefix',step0,'wait matches',total)
    write(report/v/'独立起步'/(tag+'_回中对照.json'),dict(code=sha(Path(__file__)),plan=sha(reg),t=tag,v=v,whole_trial=False,scored=False,
          matched_steps=step0,wait_matched_steps=total,clocks=reference,records=results))
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
