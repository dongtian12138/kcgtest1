"""Summarize alternative single-grip tests under the original guard.
No row is an independent approach or a completed fresh hold assessment."""
from 进度 import *
from 起扣复现 import pilot
from 试段 import control
from 起点与独立整程 import controller_difference
from 手册量程 import longest
from 承载切换复核 import group
def review(variant):
    key='同抓/bearing_transfer+observable_drive+interval_grip/'+variant
    v='P74'
    f,=(O/v/key).glob('C_L15_298_*.json')
    x=D/f.relative_to(O).with_suffix('');d=x/'记录'
    z=read(f);stamp=read(x/'登记.json')
    assert z['entry']==stamp and not z['scored']and not stamp['scored']
    assert sha(d/'receipt.json')==z['receipt'] and stamp['candidate']==variant
    assert sha(x/'登记.json')==read(d/'receipt.json')['registration']
    assert stamp['program']['program']==hashlib.sha256(control(v,variant).encode()).hexdigest()
    changes=controller_difference(spec('P75'),spec(v)['assembly'],stamp['program'])
    assert set(changes)=={'finish/continuous.cpp'}
    sh=stamp['signals']['finish/trajectory.csv.at_298']
    assert read(d/'receipt.json')['source']==sh
    doc=lines(d/'trace.csv.qualification')[0]
    assert doc==z['transfer'][0]and int(doc['turn'])==298
    hold=z['held3'];permit=z['open']
    f123=pilot(v,d/'2.f64',22)
    h=pilot(v,d/'thread.f64',18)
    assert len(f123)==len(h)==z['steps']
    q=pilot(v,d/'trace.csv.guard',78)
    assert np.array_equal(f123[:,[19,13,7]].max(0),z['peak'])
    gs=q[np.isin(q[:,1],[298,299,300,301,302,303])]
    rs=gs[:,[60,59,58]]
    alerts=[a for a in z['alerts']if int(a['event'])>0 and int(a['index'])<=303]
    terminal={}
    if hold:
        tail=h[-23040:]
        assert permit and not alerts and not z['fixture'] and (tail[:,9:11]>0.).all()
        assert (tail[:,13]==128).all()and (tail[:,14]>0).all()and not f123[-23040:,[16,10,4,9,15,21]].any()
        terminal=dict(steps=len(tail),min_thread_N=float(tail[:,9].min()),min_stop_N=float(tail[:,10].min()),
                      min_pairs=int(tail[:,13].min()))
    masked=lines(d/'trace.csv.forces')
    n=sum(int(i['steps']) for i in masked if 298<=int(i['index'])<=303)
    assert 0<n<=len(h)
    forces=f123[:n,[19,13,7]]
    acc=np.cumsum(np.vstack([np.zeros(3),forces]),axis=0)
    tests=int(doc['challenge_n'])
    work=float(doc['actual_work_J']);required=float(doc['required_J'])
    r=dict(mode=variant,trial=str(f.relative_to(O)),reference=sh,source=sha(f),
           control=stamp['program']['program'],stored=sha(x/'登记.json'),fixture=z['fixture'],time_steps=n,
           peak_N=forces.max(0).tolist(),force100_N=((acc[768:]-acc[:-768])/768.).max(0).tolist(),
           long_over30_ms=[1000.*longest(vv>30,7680.)for vv in forces.T],
           risk_N=rs.max(0).tolist(),risk_over30_packets=[int(round(longest(vv>30,1))) for vv in rs.T],
           events=alerts,max_seat_N=float(h[:n,10].max()),proof_n=tests,
           measured=float(doc['approach_peak_Nm']),target=float(doc['required_Nm']),
           capacity=float(doc['balanced_capacity']),measured_work=work if tests else None,
           required_work=required if tests else None,residual_mJ=1000*(work-required) if tests else None,
           advanced_mm=z['grips'][0]['advance_mm'],nut_deg=z['grips'][0]['relative_deg'],
           same_window_short=permit,held3=hold,last=terminal)
    if variant in ('tangent_equal','resultant_share','lateral_release'):
        sync=group(variant,24960,variant!='lateral_release',True)
        assert len(sync['whole_turn_overlap'])==6
        r.update(overlap_rows=sync['whole_turn_overlap']['2.f64']['rows'])
    screen=O/v/'分段余量'/('-'.join(x.relative_to(D/v).parts)+'.json')
    if screen.exists():
        c=read(screen);assert c['evidence']==sha(x/'登记.json')
        r.update(screen=sha(screen),clearance_mm=c['lower_mm'])
    return r
def audit(names):
    items=[review(m)for m in names]
    assert len({i['reference']for i in items})==1
    for r in items:
        print(r['mode'],[e['index']for e in r['events']],max(r['risk_over30_packets']),round(max(r['peak_N']),3),
              round(max(r['force100_N']),3),round(r['measured']-r['target'],5),
              None if r['residual_mJ']is None else round(r['residual_mJ'],4),r['held3'],r.get('clearance_mm'))
    write(O/'P75/卸力前后对照.json',dict(assessed_actions=[298,303],scored=False,rows=items,script=sha(Path(__file__))))
if __name__=='__main__':assert __debug__;audit(sys.argv[1:])
