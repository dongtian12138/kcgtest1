"""Passive post-hoc check of whether recent feed still follows the hand.
The diagnostic observes only past controller records. It never modifies
motion, grants a withdrawal or labels a jam in hardware. Simulation truth
is appended only after observation windows have been selected."""
from pathlib import Path
import sys,csv,math,json
from 比对实参 import report,read,sha,write
def recent(measures,turns,loads,encoder):
    data=[];slope=.00762/(2.*math.pi*.020)
    lift=.020*(.45+slope)/(1.-.45*slope)
    for j in sorted(measures):
        if any(k not in measures for k in (j-15,j-30)):continue
        taps=[measures[k]for k in (j-30,j-15,j)]
        indices=[j-27,j-12]
        if any(k not in turns or k not in loads for k in indices):continue
        a,b=[turns[k]for k in indices];p=[loads[k]for k in indices]
        # Two completed forward turns between three successive height
        # observations. Exclude reversals, different supports and the crown.
        if any(x['success']!='1'or x['reject']!='0'or x['near']!='0'or int(x['n'])<60 for x in taps):continue
        if len({x['operating']for x in taps})!=1 or len({x['thrust_N'] for x in p})!=1:continue
        if any(min(float(y['command_deg']),float(y['wrist_deg']))<=0. or int(y['turn_samples'])<24 for y in [a,b]):continue
        # Only a scale for observability: no assumption that the hand is
        # kinematically locked to the ring. The full play envelope is 1 mm.
        scale=7.62*sum(float(u['command_deg'])for u in (a,b))/360.
        if scale<=1.+encoder:continue
        measured=float(taps[0]['observed'])-float(taps[-1]['observed'])
        same_load=[float(u['axial_N'])for u in taps]
        diff=max(same_load)-min(same_load)
        same=diff<=3.*math.hypot(*[float(y['sigma_N'])for y in p])
        margins=[]
        for y,l in zip((a,b),p):
            margin=float(y['Mavg_Nm'])-float(l['open_Nm'])-.500-3.*float(l['sigma_Nm'])
            margin-=lift*(abs(float(y['Favg_N'])-float(l['open_N']))+3.*float(l['sigma_N']))
            margins.append(margin)
        # This is an alarm candidate only. A .1 mm encoder step is not an
        # accuracy guarantee on rim height or a new termination tolerance.
        flag=same and abs(measured)<=encoder and min(margins)>0.
        data.append(dict(from_tap=j-30,to_tap=j,turns=indices,request_scale_mm=scale,
            observed_change_mm=measured,measured_load_N=same_load,similar_load=same,drag_residual_Nm=margins,
            comparable=same,estimated_full_turns_deg=[float(y['est_turn_deg'])for y in (a,b)],
            wrist_deg=[float(y['wrist_deg'])for y in (a,b)],thrust_command_N=float(p[0]['thrust_N']),
            possible_missed_feed=flag))
    return data
def assess(U,v,t):
    path=U/v/'新策略/联试整程/整程'/t;log=path/'finish';base=report/v/'地面';source=base/'整程'/(t+'.json')
    meta=read(path/'manifest.json');assert read(source)['receipt']['trial_manifest']==sha(path/'manifest.json')
    files={}
    def record(key):
        n='finish/trajectory.csv.'+key;files[n]=sha(path/n);assert files[n]==meta[n]
        with (path/n).open()as f:return list(csv.DictReader(f))
    import numpy as np
    a=path/'start/carry.npz';assert meta['start/carry.npz']==sha(a)
    with np.load(a)as pack:encoder=float(str(pack['line']).split(',')[16])
    encoder=round(encoder,12);assert encoder==.1
    steps={int(x['index']):x for x in record('policy')if x['record']=='turn'}
    measured={int(x['index']):x for x in record('datum')};force={int(x['index']):x for x in record('lock')}
    rows=recent(measured,steps,force,encoder)
    # True load, angle and progress only enter the following comparisons.
    truth={int(y['index']):y for y in record('forces')if int(y['index'])>=0}
    for b in rows:
        i,j=b['from_tap'],b['to_tap']
        b.update(body_change_mm=float(truth[j]['depth1'])-float(truth[i]['depth1']),
            net_spin_deg=math.degrees(float(truth[j]['spin1'])-float(truth[i]['spin1'])),
            signed_spin_on_turns_deg=[math.degrees(float(truth[k]['spin1'])-float(truth[k]['spin0']))for k in b['turns']],
            max_thread_N=max(float(truth[k]['max_thread'])for k in b['turns']))
    detail=[]
    for k,y in sorted(steps.items()):
        pt=truth[k]
        detail.append(dict(index=k,command_deg=float(y['command_deg']),wrist_deg=float(y['wrist_deg']),
            estimated_deg=float(y['est_turn_deg']),estimated_total_deg=float(y['est_total_deg']),
            observed_wrist_feed_mm=float(y['axial_mm']),thrust_N=float(force[k]['thrust_N']),
            moment_Nm=float(y['Mavg_Nm'])-float(force[k]['open_Nm']),start_mm=float(pt['depth0']),end_mm=float(pt['depth1']),
            body_advance_mm=float(pt['depth1'])-float(pt['depth0']),actual_ring_body_deg=math.degrees(float(pt['spin1'])-float(pt['spin0'])),
            peak_thread_N=float(pt['max_thread']),peak_stop_N=float(pt['max_stop'])))
    marked=[i['to_tap']for i in rows if i['possible_missed_feed']]
    print(t,len(rows),marked,[(r['from_tap'],r['to_tap'],round(r['observed_change_mm'],5),round(r['net_spin_deg'],3))for r in rows if r['possible_missed_feed']][:2])
    write(base/'跨抓进给'/(t+'.json'),dict(version=v,tag=t,receipt=sha(source),program=sha(Path(__file__)),logs=files,
        encoder_mm=encoder,carry=sha(a),possible_missed_feed_at=marked,windows=rows,motion=detail,offline=True,score_updated=False,
        note='Windows overlap. Use as a diagnostic only, not pass counts or a validated threshold. The learned angle and true hinge movement differ.'))
if __name__=='__main__':
    assert __debug__
    for t in sys.argv[3:]:assess(Path(sys.argv[1]),sys.argv[2],t)
