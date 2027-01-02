"""Short command-only intervention. Keep original lead, torque test,
release, overload and grading code. No point in the alternative is a grade."""
from 进度 import *
from 起扣复现 import pilot
from 起点与独立整程 import diff,controller_difference
from 试段 import control
from 封存 import reference_rows
from 临界复算 import sources
def audit(v,t,j,k):
    p,g,o=paths(v,t);mode='pace_all_load'
    ix=Path('试段')/mode/f'{t}_{j}_{k}'
    sub=(O/v/ix).with_suffix('.json')
    d=D/v/ix/'记录'
    query=read(d.parent/'登记.json');test=read(sub)
    assert not test['score'] and not query['scored'] and query==test['plan']
    assert query['program']['program']==hashlib.sha256(control('P76',mode).encode()).hexdigest()
    assert set(controller_difference(spec('P76'),spec(v)['assembly'],query['program']))=={'finish/continuous.cpp'}
    station=f'finish/trajectory.csv.at_{j}'
    assert read(p/'manifest.json')[station]==sha(p/station)==query['inputs'][station]
    assert read(d/'receipt.json')['registration']==test['inputs']==sha(d.parent/'登记.json')
    # Validate original input even when the primary lives in cold storage.
    r=lines(p/'finish/trajectory.csv.forces')
    rows=[x for x in r if j<=int(x['index'])<=k]
    i0=sum(int(x['steps'])for x in r if 0<=int(x['index'])<j)
    i1=i0+sum(int(x['steps'])for x in rows)
    assert i0==query['pre_steps'] and int(rows[0]['index'])==j and int(rows[-1]['index'])==k
    data=[]
    for item in ('previous','alternative'):
        actual=item=='previous'
        if actual:
            a=reference_rows(v,t,g/'2.f64',22,i0,i1);h=reference_rows(v,t,p/'finish/m2_steps.f64',18,i0,i1)
            q=reference_rows(v,t,p/'finish/trajectory.csv.guard',78,i0//32,i1//32)
            ref=a;ends=rows
        else:
            a=pilot(v,d/'2.f64',22);h=pilot(v,d/'thread.f64',18);q=pilot(v,d/'trace.csv.guard',78)
            ends=[x for x in lines(d/'trace.csv.forces')if j<=int(x['index'])<=k]
            assert diff(a,ref)==test['streams']['2.f64']['common']
        assert len(a)==len(h)>=sum(int(x['steps'])for x in ends)
        steps=int(ends[0]['steps']);z=a[:steps,[19,13,7]]
        buf=np.cumsum(np.vstack([np.zeros(3),z]),axis=0);avg=(buf[768:]-buf[:-768])/768.
        digit,tip=map(int,np.unravel_index(z.argmax(),z.shape))
        s=ends[0];m=768
        tau=.001*a[:steps,[20,14,8]].sum(1);c=np.cumsum(np.r_[0.,tau])
        data.append(dict(arm=item,steps=steps,physical_first=hashlib.sha256(memoryview(a[:1])).hexdigest(),
            peak_N=z.max(0).tolist(),peak100_N=avg.max(0).tolist(),
            effort_at_peak_Nm=float(tau[digit]),peak100_Nm=float(((c[m:]-c[:-m])/m).max()),
            duration_high_ms=((z>30).sum(0)/7.68).tolist(),active_turn_deg=math.degrees(float(s['spin1'])-float(s['spin0'])),
            advance_mm=float(s['depth1'])-float(s['depth0']),end_body_mm=float(ends[-1]['depth1']),
            stop_N=float(s['max_stop']),events=int((q[:,71]>0).sum()),fixture_samples=int((a[:,[9,15,21]]>0).any(1).sum())))
    assert data[0]['physical_first']==data[1]['physical_first']
    write(O/'P76'/('腕矩限速-'+t+'.json'),dict(v=v,t=t,j=j,k=k,scored=False,primary=sha(o/'整程.json'),
         pilot=sha(sub),changes=mode,original_program=spec(v)['assembly']['finish/continuous.cpp'],
         program=query['program']['program'],station=query['inputs'][station],streams=test['streams'],
         metrics=data,reader=sha(Path(__file__))))
    for a in data:print(a['arm'],np.round(a['peak_N'],2),np.round(a['peak100_N'],2),round(a['advance_mm'],6),round(a['active_turn_deg'],4),a['events'])
if __name__=='__main__':assert __debug__;audit(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
