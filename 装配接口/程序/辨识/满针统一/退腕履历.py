"""Localise incomplete load transfer in an ungraded pressure reversal.
Read wrist encoder, root channels and separate physical ledgers. No
stream is available to the decision process during this analysis.
"""
from 候选握持 import *
from 步间界限 import pilot
def candidates():
    for v,s in roster():yield v,s
    for v,label,key,first,end in [('P59','confirmed_seal+sector_load','C_L17',224,226),('P60','phase_grid+sector_load','C_L09',209,211)]:
        for f in sorted((O/v/'同抓'/label).glob('*_lift/'+key+f'_{first}_*.json')):
            yield v,str(f.relative_to(O/v).with_suffix(''))
def check(v,s):
    source=O/v/(s+'.json')
    if not source.is_file():return []
    d=D/v/s/'记录';q=read(source);info=q['entry'];t=info['case']
    assert q['receipt']==sha(d/'receipt.json') and read(d.parent/'登记.json')==info and not q['scored']
    assert not read(d/'run.json')['warnings']
    a=get(v,d/'trace.csv.guard',78);y=get(v,d/'2.f64',22);b=get(v,d/'trace.csv.sensing',14);h=get(v,d/'thread.f64',18)
    assert np.array_equal(a[:,:2],b[:,:2])
    shift=int(a[0,0])-round(a[0,3]*7680)
    outcomes=[]
    for x in lines(d/'trace.csv.transfer_state'):
        at=int(x['hit']);op=int(x['index'])-1
        if at<=0:continue
        point=at-shift-1;last=int(x['step'])-shift
        assert point>0 and last<=len(y)
        valid=(a[:,0]>=at)&(a[:,1]==op)
        window=a[valid];tick=b[valid]
        elapsed=(window[:,0]-at)/7680
        assert abs(elapsed[0])<1.e-8 and np.all(np.diff(window[:,0])==32)
        z=window[:,27]-window[0,27]
        qn=float(read(paths(v,t)[0]/'start/start.json')['case']['quant'])
        assert abs(qn-.1)<1.e-8
        # Command data are arranged in native digit order. Present
        # physical results in F1 F2 F3 order as in other reports.
        step=math.pi/1440.
        actual=(window[0,10:13]-window[:,10:13])/step
        goal=(window[0,10:13]-window[:,64:67])/step
        lag=window[:,16:19]
        sl=slice(point,last)
        points=y[sl][:,[19,13,7]];ends=points[-768:]
        prior=info['signals'][f"finish/trajectory.csv.at_{info['start']}"]
        begin=int(window[0,0]);j=op-2
        ledger=O/v/'松力轨迹'/('-'.join(Path(s).parts)+'_'+str(op)+'_步间.json')
        if not ledger.is_file():pilot(v,t,s,op)
        bounds=read(ledger)
        finite=ledger.with_name(ledger.name.replace('步间','有限面'))
        assert sha(finite)==bounds['finite'] and read(finite)['tick']==at
        assert bounds['observer']==sha(HERE/'步间界限.py')
        znew=bool(int(x['new_ready']));rise=actual.max(axis=0)[::-1]
        peak=y[:,[19,13,7]].max(0)
        rec=dict(v=v,t=t,s=s,op=op,reference=sha(source),anchor=prior,driver=info['candidate'],proof_trigger=at,
            trigger_start_mm=window[0,27],reported_displacement_mm=[z.min(),z.max(),z[-1]],
            min_measured_from_low_point_drop_mm=qn,arm_command_span_mm=np.ptp(tick[:,9]),
            elapsed_s=elapsed[-1],last_bend_Nm=lag[-1,::-1].tolist(),endpoint=x,
            max_actual_ticks=rise.tolist(),max_requested_ticks=goal.max(axis=0)[::-1].tolist(),
            during_release_max_plug_N=points.max(0).tolist(),tail_100ms_max_plug_N=ends.max(0).tolist(),tail_100ms_mean_plug_N=ends.mean(0).tolist(),
            final_seat_N=h[last-1,10],full_branch_fixture_steps=q['fixture'],full_branch_alerts=len(q['alerts']),
            full_branch_plug_N=peak.tolist(),tested_only_to=info['last'],aperture_ready=znew,
            finite_mm=read(finite)['signed_mm'],motion_bounds=bounds['bounds'],short_unscored=True)
        outcomes.append(rec)
        print(t,op,info['candidate'],int(znew),np.round(rec['reported_displacement_mm'],2),
             np.round(rec['tail_100ms_mean_plug_N'],3),np.round(min(rec['finite_mm']),4),q['fixture'])
    return outcomes
def collect():
    out=[rec for v,s in candidates()for rec in check(v,s)]
    write(O/'视觉落指/松指与实抬.json',dict(reader=sha(Path(__file__)),scored=False,rows=out))
if __name__=='__main__':assert __debug__;collect()
