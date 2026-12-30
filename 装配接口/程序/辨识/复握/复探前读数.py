"""Check the phase of the bridge measurement and compare both executions.
Old and new decisions are separate. Physical feed, load, alarms, images and
agreement with the preceding trajectory are checked after the simulations."""
from pathlib import Path
import sys,json,os,math
import numpy as np
from 整段复核 import sha,table,latch,read,digest
from 止口复算 import assess
from 整程存证 import grasp_ledger
def band(q):
    return 3*.45*.0236*max(0.,min(q[0])-q[1])/.120
def data(p):
    log=table(p/'trace.csv.qualification')
    a=np.memmap(p/'trace.csv.guard','<f8','r').reshape(-1,78)
    tests=table(p/'trace.csv.preload');steps=table(p/'trace.csv.forces')
    out={}
    for q in log:
        u=int(q['turn']);e=next(v for v in tests if int(v['turn'])==u)
        first=a[a[:,1]==u];next1=a[a[:,1]==u+1]
        if e['assisted']!='1' or len(first)<24 or len(next1)<24:continue
        assert np.all(first[:,2]==6) and np.all(next1[:,2]==0)
        assert np.max(abs(np.diff(first[-24:,0])-32.))==0
        assert np.max(abs(np.diff(next1[-24:,0])-32.))==0
        noise=float(e['bridge_band_Nm'])
        moving=first[-24:,16:19].mean(0);settled=next1[-24:,16:19].mean(0)
        end=next(v for v in steps if int(v['index'])==u+5)
        out[u]=dict(action=u,band_Nm=noise,moving_first_step=int(first[-24,0]),moving_last_step=int(first[-1,0]),
            rest_first_step=int(next1[-24,0]),rest_last_step=int(next1[-1,0]),moving_bridge_Nm=moving[::-1].tolist(),
            rest_bridge_Nm=settled[::-1].tolist(),moving=band((moving,noise)),rest=band((settled,noise)),
            employed=float(q['balanced_capacity']),eligible=bool(int(q['eligible'])),pause=bool(int(e['pause'])),
            opening_accepted=bool(int(e['accepted'])),vote=bool(int(q['current'])),end_depth_mm=float(end['depth1']),last_min_stop_N=float(end['min_stop']))
    return out
def compare(p,ref,first,last):
    old=table(ref/'trace.csv.forces');now=table(p/'trace.csv.forces')
    start=sum(int(k['steps'])for k in old if 0<=int(k['index'])<first)
    finish=sum(int(k['steps'])for k in old if 0<=int(k['index'])<=last)
    new=sum(int(k['steps'])for k in now if 0<=int(k['index'])<=last)
    tracks={}
    for key,w in [('2.f64',22),('thread.f64',18),('pressure.f64',12),('trace.csv.poses',31),('trace.csv.guard',78),('trace.csv.mesh',4),('trace.csv.sensing',14),('bearing.f64',9)]:
        a,b=[np.memmap(path/key,'<f8','r').reshape(-1,w)for path in (ref,p)]
        if w in (78,14):
            a=a[(a[:,1]>=first)&(a[:,1]<=last)];b=b[b[:,1]<=last]
        else:a=a[start:finish];b=b[:new]
        n=min(len(a),len(b));z=np.flatnonzero(np.any(a[:n].view('<u8')!=b[:n].view('<u8'),axis=1))
        shared=int(z[0])if len(z)else n
        tracks[key]=dict(old_rows=len(a),new_rows=len(b),matched=shared,same=len(a)==len(b)==shared,
              old_stream=sha(ref/key),new_stream=sha(p/key))
    return dict(common=tracks,match=all(e['same']for e in tracks.values()),original=finish-start,changed=new)
def verify(z,dst,tag):
    v=tag.split('_')[0];e=z/'新策略/终检版';p=e/'静置'/v/tag;early=e/'提前'/v/tag
    original=z/'记录'/tag if (z/'记录'/tag).exists()else e/'整程'/tag
    recipe=read(p.parent/'build.json');q=read(p/'receipt.json')
    assert not q['scored'] and q['build']==sha(p.parent/'build.json')
    assert all(h==sha(p.parent/'模型'/k)for k,h in recipe['source'].items())
    assert recipe['pair_source']==sha(Path(__file__).with_name('静置复核.py'))
    assert not read(p/'run.json')['warnings']
    start=q['station'];r=data(p);base=data(early);history=table(p/'trace.csv.pair')
    for k,u in r.items():
        t=next(x for x in history if int(x['turn'])==k)
        assert abs(u['rest']-u['employed'])<1.e-9,(k,u)
        assert abs(u['rest']-float(t['stationary']))<1.e-9
        assert u['eligible']==(u['rest']>=.55)
        assert abs(u['moving']-float(t['moving']))<1.e-8
        b=base[k]
        assert abs(b['moving']-b['employed'])<1.e-8
        if t['permission']=='1':
            assert u['vote']and u['opening_accepted'] and not u['pause']
            assert t['prior_work']==t['work']==t['opposite']=='1'
            assert r[k-15]['action']==k-15
    assert len(r)>=2
    motion=compare(p,early,start,start+20);terminal=latch(p,start)
    gates=table(p/'trace.csv.regrasp');release=any(int(a['release'])for a in gates)
    has_final=any(int(s['index'])==-1 for s in table(p/'trace.csv.forces'))
    contacts=grasp_ledger(p/'trace.csv.forces',np.memmap(p/'2.f64','<f8','r').reshape(-1,22),has_final)
    proof=None
    if has_final:
        proof=assess(original,p)
        assert release and table(p/'trace.csv.departure')[-1]['observed']=='CLEAR'
    record=dst/'光学/静置'/v/(tag+'_active.json')
    if (p/'camera/optics.jsonl').exists():
        pic=read(record)
        assert pic['driver_log']==sha(p/'camera/optics.jsonl') and pic['decision']==gates[-1]
    else:record=None
    out=dict(case=tag,program=sha(Path(__file__)),station=start,scored=False,receipt=q,model=recipe['baseline'],
        previous=base,proposed=r,pairs=history,gates=gates,trajectory=motion,alarmed=table(p/'trace.csv.events'),
        optics_sha=sha(record)if record else None,issued=release,departed=has_final,result=read(p/'run.json')['decision'],hold=proof,
        physical=terminal,ring=contacts)
    path=dst/'复探前';path.mkdir(exist_ok=True,parents=True)
    (path/(tag+'.json')).write_text(json.dumps(out,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
    print(tag,motion['match'],motion['original'],motion['changed'],release,has_final,proof and proof['min_stop_N'],terminal['peak_finger_F123_N'])
if __name__=='__main__':
    assert __debug__;verify(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
