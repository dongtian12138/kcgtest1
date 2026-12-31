"""Local bench readback. Exact common sensor inputs first, then measured
duration, torque split, retained displacement and departures independently.
Never use the sleeve or flange record as a control input."""
from pathlib import Path
import sys,hashlib,json,math
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整段复核 import latch,table,sha,read
def records(p,k):
    m=table(p/'trace.csv.forces')
    return sum(int(x['steps'])for x in m if 0<=int(x['index'])<k)
def series(p,k,w):
    return np.memmap(p/k,'<f8',mode='r').reshape(-1,w)
def pair(a,b,start,trial):
    shared={};pre=records(a,start);assert records(b,start)==0
    row=None
    for k,w in [('2.f64',22),('bearing.f64',9),('pressure.f64',12),('thread.f64',18),('trace.csv.poses',31),
                ('trace.csv.mesh',4),('trace.csv.guard',78),('trace.csv.sensing',14)]:
        offset=pre//(32 if w in (14,78)else 1)
        x=series(a,k,w)[offset:];y=series(b,k,w);n=min(len(x),len(y))
        bad=np.where(np.any(x[:n].view('<u8')!=y[:n].view('<u8'),axis=1))[0]
        same=int(bad[0]) if len(bad)else n
        info=dict(common=same,source_offset=offset,width=w,source=sha(a/k),candidate=sha(b/k),
                   prefix=hashlib.sha256(y[:same].tobytes()).hexdigest())
        if len(bad)and w==78:
            assert y[same,1]==x[same,1]==start
            assert x[same,:43].tobytes()==y[same,:43].tobytes()
            row=dict(packet=same,age=float(x[same,3]),step=int(x[same,0]),finger_signal_Nm=x[same,13:16].tolist(),
                   common_target_before_N=float(x[same,-1]),common_target_after_N=float(y[same,-1]),
                   modified_columns=np.flatnonzero(x[same]!=y[same]).tolist(),input_digest=hashlib.sha256(x[same,:43].tobytes()).hexdigest())
        shared[k]=info
    assert min(q['common']for q in shared.values() if q['width']not in (14,78))>=trial['unchanged_min_seconds']*7680
    if trial['method']=='project':
        assert row is not None and min(row['modified_columns'])>=43
        guard=series(b,'trace.csv.guard',78)
        assert shared['trace.csv.poses']['common']>=row['step']-guard[0,0],row
    return pre,shared,row
def evaluate(p,start):
    s=records(p,start);fin=records(p,start+6)
    f=latch(p,start)
    assert f['since_turn']==fin-s
    phases={r['index']:r for r in f['stages']}
    steps={int(r['index']):r for r in table(p/'trace.csv.forces')}
    after=float(steps[start+5]['depth1']);before=float(steps[start]['depth0'])
    Q=series(p,'trace.csv.guard',78);turn=Q[Q[:,1]==start]
    risk=turn[:,58:61].max(1);hot=risk>=26.2
    speed=np.clip((26.2-risk)/4.8,0.,1.)
    projected=np.sqrt(np.maximum(0.,21.4**2-np.mean(turn[:,46:49]**2+turn[:,49:52]**2,axis=1)))
    commands=[x for x in table(p/'trace.csv.policy')if int(x['index'])==start and x['record']=='turn']
    G=series(p,'2.f64',22)
    M=np.memmap(p/'digits.f32.split','<f4',mode='r').reshape(-1,3,8)
    details=[]
    for i in [start,start+2]:
        k=records(p,i);end=records(p,i+1)
        h=G[k:end,[20,14,8]]*.001;l=-M[k:end,::-1,2:4].astype(float)
        assert np.max(abs(h-l.sum(2)))<1.e-6
        count=min(768,end-k);sums=np.cumsum(np.r_[0.,h.sum(1)]);a=(sums[count:]-sums[:-count])/count
        first=int(np.argmax(a));mean=l[first:first+count].mean(0)
        details.append(dict(action=i,steps=end-k,ring_deg=phases[i]['sleeve_deg'],body_mm=phases[i]['feed_mm'],
                normal_Nm=mean[:,0].tolist(),shear_Nm=mean[:,1].tolist(),max_moment_Nm=float(a[first]),window=count,
                first_step=k+first,peak_N=phases[i]['peak_N'],stop_N=phases[i]['stop_max_N']))
    alarm=[r for r in table(p/'trace.csv.events')if int(r['index'])>=start and int(r['event'])>0]
    gate=next(x for x in table(p/'trace.csv.regrasp') if int(x['turn'])==start)
    return dict(receipt=sha(p/'receipt.json'),during=f,moments=details,policy=commands,gate=gate,alarm=alarm,
         through_open_s=(fin-s)/7680.,before_mm=before,final_mm=after,retained_mm=after-before,
         packets=len(turn),no_speed_packets=int(hot.sum()),average_scale=float(np.mean(speed)),max_risk_N=float(max(risk)),
         main_base_N=np.percentile(turn[:,-1],[0,25,50,75,100]).tolist(),
         projected_N=np.percentile(np.clip(projected,.55/(3*.45*.0236),19.6),[0,25,50,75,100]).tolist())
def check(d,v,tag,method):
    directory=v/'合力';name=tag+'_'+method
    e=d/'终检版';path=directory/(name+'_登记.json');reg=read(path)
    assert reg['program']==sha(here/'合力换算.py')
    old=d/'随环复位/C'if tag=='C_L01'else e/'对槽同姿/carry'
    new=d/'合力输入'/method/tag.split('_')[0]
    before=old/tag;now=new/tag;k=reg['from_grip']
    assert reg['source']==sha(before/'receipt.json')and reg['control']==sha(new/'build.json')==read(now/'receipt.json')['build']
    assert reg['state']==sha(before/f'trace.csv.at_{k}')==sha(now/f'trace.csv.at_{k}')
    assert not reg['scored']and not reg['from_tray']and not read(now/'run.json')['warnings']
    source=read(old/'build.json')['source'];target=read(new/'build.json')['source']
    delta=sorted(f for f in target if source.get(f)!=target[f])
    assert delta==reg['changes'] and set(delta)<={'finish/continuous.cpp','control/load_guard.hpp'}
    assert all(sha(new/'模型'/f)==n for f,n in target.items()) and set(source)==set(target)
    first,match,action=pair(before,now,k,reg)
    a,b=[evaluate(f,k)for f in [before,now]]
    assert a['before_mm']==b['before_mm']
    def peak(x):return max(x['during']['peak_finger_F123_N'])
    ok=bool(b['retained_mm']>a['retained_mm'] and peak(b)<=peak(a) and not b['alarm'] and not b['during']['flange_steps']
        and not b['during']['cable_contact_bytes']and b['gate']['release']=='0')
    out=dict(tag=tag,control=method,scored=False,registration=sha(path),code=sha(Path(__file__)),readback=sha(here/'整段复核.py'),
        first_step=first,common_physics=True,delta=delta,same=match,before=a,after=b,admissible=ok,first_response=action)
    (directory/(name+'.json')).write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    for t in [a,b]:
        print('retained',t['retained_mm'],'peak',t['during']['peak_finger_F123_N'],'stop',t['during']['peak_stop_N'],'S',t['no_speed_packets'],'of',t['packets'])
    print('meets interim comparison',ok,match['2.f64']['common'],b['gate'])
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:5])
