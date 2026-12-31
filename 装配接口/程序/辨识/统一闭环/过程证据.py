"""Reconcile all driven rotations against historical motions and localise
where actual load and controller permission first occur. No outcome is set.
The envelope in the report retains extrema, not sparse video samples."""
from 支点 import *
from 指令与驱动 import raw
import numpy as np,math
def check(u,v,t):
    p=u/v/'新策略/联试整程/整程'/t
    h=p/'finish';m=p.with_name(t+'-meter')
    o=BASE.parent/v/'地面';entry=o/'整程'/(t+'.json');k=read(entry)
    b=u/'V10/新策略/联试整程/整程'/t
    prev=read(b/'manifest.json')
    assert sha(b/'manifest.json')==read(BASE/'地面/整程'/entry.name)['receipt']['trial_manifest']
    current=read(p/'manifest.json');assert sha(p/'manifest.json')==k['receipt']['trial_manifest']
    res=read(o/'受力全窗'/entry.name);assert res['source']==sha(entry)
    hist=read(o/'开手逐次'/entry.name);arms=read(o/'反向运动'/entry.name)
    servo=read(o/'跨抓进给'/entry.name)
    motions={x['index']:x for x in servo['motion']}
    rot={x['action']:x for x in arms['segments']}
    hand={x['turn']:x for x in hist['openings']}
    ref=read(BASE/'地面/跨抓进给'/entry.name)
    prior={x['index']:x for x in ref['motion']}
    curves=table(h/'trajectory.csv.forces')
    groups={};clock=0
    for row in curves:
        i=int(row['index']);n=int(row['steps'])
        if i<0 or n<=0:continue
        groups[i]=(clock,clock+n,row)
        clock+=n
    assert clock==k['receipt']['late']
    y=raw(m/'2.f64',22);z=raw(h/'m2_steps.f64',18)
    assert len(y)==len(z)==clock
    assert sha(h/'m2_steps.f64')==current['finish/m2_steps.f64']
    assert sha(m/'2.f64')==read(m/'summary.json')['stages']['finish']['file_sha256']
    s=raw(h/'trajectory.csv.sensing',14);packet=raw(h/'trajectory.csv.guard',78)
    assert np.array_equal(s[:,0:2],packet[:,:2])
    a=np.flatnonzero(z[:,10]>0)
    first=None
    if len(a):
        n=int(a[0])
        first=dict(action=next(i for i,(left,right,_)in groups.items()if left<=n<right),
                step=n,time_s=float(y[n,0]),stop_N=float(z[n,10]),thread_N=float(z[n,9]),depth_mm=float(z[n,16]))
        assert first['action']==hist['first_contact']
    claims=[v for v in hand.values()if v['permitted']]
    signal=None
    if claims:
        j=claims[0]['open'];lo,hi,_=groups[j]
        assert len(claims)==1
        signal=dict(action=j,first=lo,end=hi,first_t=float(y[lo,0]),end_t=float(y[hi-1,0]),n=hi-lo,
             stop_min_N=float(z[lo:hi,10].min()),thread_min_N=float(z[lo:hi,9].min()),measured_min_depth=float(z[lo:hi,16].min()),
             simultaneous_steps=int(((z[lo:hi,10]>0)&(z[lo:hi,9]>0)).sum()),hand_steps=int((y[lo:hi,[16,10,4,21,15,9]]>0).any(axis=1).sum()))
        if k['mechanical_observation']:
            assert first and first['step']<lo and signal['simultaneous_steps']==hi-lo and not signal['hand_steps']
    periods=[]
    for j,row in motions.items():
        a,b0,r=groups[j];other=prior.get(j);cmp='finish/trajectory.csv.at_'+str(j)
        assert current[cmp]==sha(p/cmp)
        observed=rot[j];xs=y[a:b0];relative=math.degrees(float(xs[-1,3])-float(r['spin0']))
        assert abs(relative-row['actual_ring_body_deg'])<1.e-5
        assert abs(observed['ring_body_deg']-relative)<2e-4
        indices=packet[:,1]==j
        measured=s[indices];guard=packet[indices]
        assert len(measured)
        opening=hand.get(j)
        last=groups[opening['open']][1]if opening else b0
        max_contact=y[a:last,[19,13,7]].max(0).tolist()
        periods.append(dict(turn=j,t0_s=float(r['t0']),t1_s=float(r['t1']),open_t_s=float(y[last-1,0])if opening else None,
              same_station=prev.get(cmp)==current[cmp],prior_sha=prev.get(cmp),state=current[cmp],
              measured_wrist_deg=row['wrist_deg'],command_deg=row['command_deg'],body_progress_mm=row['body_advance_mm'],
              observed_wrist_progress_mm=row['observed_wrist_feed_mm'],depth_before_mm=row['start_mm'],depth_after_mm=row['end_mm'],
              hand_to_socket_deg=observed['hand_socket_deg'],ring_to_socket_deg=observed['ring_socket_deg'],
              body_to_socket_deg=observed['body_socket_deg'],ring_to_body_deg=relative,
              hand_minus_ring_deg=observed['hand_socket_deg']-observed['ring_socket_deg'],
              ring_to_socket_mm=observed['ring_socket_mm'],projected_body_mm=observed['body_socket_mm'],
              contact_all_three=observed['positive_all_three'],peak_N=max_contact,
              estimated_peak_N=guard[:,58:61][:,::-1].max(0).tolist(),actuation_steps=b0-a,
              last_depth_mm=opening['body_mm']if opening else None,highest_stop_N=float(z[a:last,10].max()),
              permission=opening and opening['permitted'],relative_prior=other and other['actual_ring_body_deg'],
              depth_after_prior=other and other['end_mm'],command_prior=other and other['command_deg']))
    assert len(periods)==len(rot)==len(hand)==len(k['regrasp'])
    rows=[]
    for digit in range(3):
        histories=[]
        for p0 in (0,1,2):
            y0=raw(m/(str(p0)+'.f64'),22)
            a0=y0[:,[19,13,7][digit]]
            histories.append(a0 if p0==2 else np.repeat(a0,4))
        force=np.concatenate(histories)
        # The charts show loads on the held connector, not shell reactions
        # from direct contact with the fixed flange (tracked separately).
        assert abs(force.max()-k['forces']['峰N'][digit])<2e-5
        peaks=np.maximum.reduceat(force,np.arange(0,len(force),1920))
        rows.append(peaks)
    assert len(rows[0])>=1 and abs(len(force)/7680.-k['elapsed'])<1.e-5
    energy=read(o/'放行边界'/entry.name)
    summary=dict(code=sha(Path(__file__)),registered=sha(entry),historical=sha(BASE/'地面/整程'/entry.name),
        version=v,tag=t,matching_prior_prefix=sum(1 for x in periods if x['same_station']),
        first_distinct=next((q['turn']for q in periods if not q['same_station']),None),first=first,permission=signal,
        n_complete_observations=energy['evaluated'],loaded_reverse=arms['loaded_reverse_command'],
        intervals_s=.25,contact_history=np.asarray(rows).T.round(4).tolist(),turns=periods,
        note='Maximum over each 250 ms interval of each fingertip force on the connector. Primary instantaneous and mean peaks use every physics step. All pose differences are offline diagnostics.')
    write(o/'过程证据'/entry.name,summary)
    print(t,'grasp count',len(periods),'same stations',summary['matching_prior_prefix'],
        'first seat',first and first['action'],'open',signal and signal['action'])
if __name__=='__main__':assert __debug__;check(Path(sys.argv[1]).resolve(),*sys.argv[2:])
