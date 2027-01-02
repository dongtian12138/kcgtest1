"""Compare work, peaks, settling and release under exactly one changed
request. Positive work margin is not an invariant of requested pressure."""
from 进度 import *
from 试段 import control
from 封存 import reference_rows
from 起扣复现 import pilot
from 控制身份 import registered
def watch(v,t,j):
    mode='reserve_work';p,g,o=paths(v,t)
    record=read(o/'整程.json')
    assert record['short_verified']and record['first_seat']
    u=Path('试段')/mode/f'{t}_{j}_{j+5}'
    desc=O/v/u.with_suffix('.json');d=D/v/u/'记录';r=read(desc)
    candidate=r['plan'];cfg=spec(v)
    assert candidate['inputs'][f'finish/trajectory.csv.at_{j}']==read(p/'manifest.json')[f'finish/trajectory.csv.at_{j}']
    assert not r['score']and not candidate['from_tray']
    assert cfg['assembly']['control/load_guard.hpp']==sha(cmodel(v)/'control/load_guard.hpp')
    assert 'regulator'not in candidate['program'] and 'isolated_contact'not in candidate['program']
    original=control(v,'exact');updated=control(v,mode)
    assert updated.replace('rad*(transfer_j::stroke+.20)+.003;', 'rad*(transfer_j::stroke+.20);')==original
    assert hashlib.sha256(updated.encode()).hexdigest()==candidate['program']['program']
    before=int(candidate['pre_steps'])
    def summarize(base):
        trunk=p/'finish/trajectory.csv'if base else d/'trace.csv'
        phases=[z for z in lines(Path(str(trunk)+'.forces'))if int(z['index'])>=j]
        assert int(phases[0]['index'])==j
        step0=before if base else 0
        total=sum(int(z['steps']) for z in phases)
        if base:
            y=reference_rows(v,t,g/'2.f64',22,before,before+total)
            h=reference_rows(v,t,p/'finish/m2_steps.f64',18,before,before+total)
        else:
            y=pilot(v,d/'2.f64',22);h=pilot(v,d/'thread.f64',18)
            assert hashlib.sha256(y).hexdigest()==r['streams']['2.f64']['sha']
            assert hashlib.sha256(h).hexdigest()==r['streams']['thread.f64']['sha']
        assert len(y)==len(h)==total
        force=y[:,[19,13,7]]
        i=sum(int(z['steps']) for z in phases if int(z['index'])<j+2)
        m=next(z for z in phases if int(z['index'])==j+2)
        assert int(m['act'])==5
        up=i+int(m['steps'])
        q,=[z for z in lines(Path(str(trunk)+'.qualification'))if int(z['turn'])==j]
        vote,=[z for z in lines(Path(str(trunk)+'.regrasp'))if int(z['turn'])==j]
        measured=float(q['actual_work_J']);required=float(q['required_J'])
        margin=(measured-required)*1000.
        threshold=float(q['required_Nm']);bound=(threshold-1.676)/np.sqrt(2.)
        crest=float(q['approach_peak_Nm'])
        eff=float(np.clip((crest-bound)/(.003*23.6*19.6),.45,1.))
        nominal=float(1.12*float(q['reference_Nm'])/(.003*23.6*eff))if crest>threshold else 0.
        def box(F):
            cum=np.cumsum(np.vstack([np.zeros(3),F]),axis=0)
            return dict(peak_N=F.max(0).tolist(),peak100_N=((cum[768:]-cum[:-768])/768).max(0).tolist(),
                        cumulative_ms=float(np.count_nonzero(F>30)/7.68),excess_Ns=float(np.maximum(0.,F-30).sum()/7680))
        held=bool(int(vote['release'])and len(y)>23040 and int(phases[-1]['index'])>=400 and
               (h[-23040:,9:11]>0).all()and(h[-23040:,13]==128).all()and(h[-23040:,14]>0).all()
               and not y[-23040:,[16,10,4,21,15,9]].any())
        return dict(first=j,end=int(phases[-1]['index']),total_steps=len(y),pre_proof=i,
             pre_sha=hashlib.sha256(memoryview(y[:i])).hexdigest(),proof=box(force[i:up]),during=box(force),
             proof_n=int(m['steps']),max_seat_N=float(h[:,10].max()),flange_count=int((y[:,[21,15,9]]>0).any(1).sum()),
             alerts=[int(a['index'])for a in lines(Path(str(trunk)+'.events')) if int(a['index'])>=j and int(a['event'])>0],
             measured_mJ=1000.*measured,required_mJ=1000.*required,margin_mJ=margin,held_3s=held,
             final_3s_min_stop_N=float(h[-23040:,10].min())if held else None,efficiency=eff,initial_pressure_N=nominal,
             radial_cap_N=.55/(.003*23.6*.45),reference_Nm=float(q['reference_Nm']),wrist_peak_Nm=crest,
             release=bool(int(vote['release'])),qualifier=q,withdrawal=vote)
    A,B=map(summarize,(True,False))
    assert A['pre_sha']==B['pre_sha']and A['pre_proof']==B['pre_proof']and A['release']and A['held_3s']
    assert all(row['common']>=A['pre_proof']//(32 if k.endswith(('guard','sensing'))else 1)-1 for k,row in r['streams'].items())
    geo=O/v/'分段余量'/('-'.join(u.parts)+'.json')
    change=dict(work_mJ=B['measured_mJ']-A['measured_mJ'],margin_mJ=B['margin_mJ']-A['margin_mJ'],
            peak_N=max(B['during']['peak_N'])-max(A['during']['peak_N']),
            probe_peak_N=max(B['proof']['peak_N'])-max(A['proof']['peak_N']),
            stop_max_N=B['max_seat_N']-A['max_seat_N'])
    rec=dict(v=v,t=t,j=j,baseline=sha(o/'整程.json'),comparison=sha(desc),program=registered(v),
             subject=candidate['program'],request_increment_J=.003,changed_grading=False,scored=False,
             baseline_segment=A,modified_segment=B,difference=change,observations=r['streams'],
             local_clearance=sha(geo),bound_mm=read(geo)['lower_mm'],reader=sha(Path(__file__)))
    write(O/v/'测功增量'/f'{t}_{j}.json',rec)
    for z in (A,B):
        print(t,z['pre_proof'],round(z['margin_mJ'],5),np.round(z['proof']['peak_N'],4),round(max(z['during']['peak_N']),5),
           z['alerts'],z['release'],z['held_3s'],z['final_3s_min_stop_N'])
    print(change,rec['bound_mm'])
if __name__=='__main__':assert __debug__;watch(sys.argv[1],sys.argv[2],int(sys.argv[3]))
