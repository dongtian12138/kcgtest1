"""Registered paired action, without inheriting credit for an entire run.
Look at angle advanced, contact peaks, and losses of support together.
The original full roll and the short trial are always separate records."""
from 进度 import *
from 起扣复现 import pilot
from 试段 import control
from 封存 import reference_rows
from 起点与独立整程 import diff,controller_difference

def score_action(f,h,row):
    n=int(row['steps'])
    assert 768<=n<=len(f) and len(h)==len(f)
    f=f[:n];h=h[:n];result=f[:,[19,13,7]]
    assert np.isfinite(f).all()and np.isfinite(h).all()
    pref=np.cumsum(np.vstack([np.zeros((1,3)),result]),axis=0)
    avg=(pref[768:]-pref[:-768])/768.
    positive=np.maximum(result-30.,0.)
    hot=np.unravel_index(np.argmax(result),result.shape)
    return dict(steps=n,duration_s=n/7680.,peak_N=result.max(0).tolist(),mean100_N=avg.max(0).tolist(),
        over30_ms=((result>30).sum(0)/7.68).tolist(),over30_impulse_Ns=(positive.sum(0)/7680.).tolist(),
        peak_at_step=int(hot[0])+1,peak_finger=int(hot[1])+1,at_peak_N=result[hot[0]].tolist(),
        at_peak_torque_Nm=float(f[hot[0],[20,14,8]].sum()*.001),
        torque_peak_Nm=float(f[:,[20,14,8]].sum(1).max()*.001),
        start_mm=float(row['depth0']),advance_mm=float(row['depth1'])-float(row['depth0']),
        turn_deg=math.degrees(float(row['spin1'])-float(row['spin0'])),
        pairs_min=int(h[:,13].min()),stop_max_N=float(h[:,10].max()),
        under_three=int(row['under_three']),under_two=int(row['under_two']),
        fixture_steps=int((f[:,[21,15,9]]>0).any(1).sum()))

def contrast(v,t,j,k,mode):
    p,g,o=paths(v,t);specification=spec(v)
    loc=Path('试段')/mode/f'{t}_{j}_{k}'
    f=(O/v/loc).with_suffix('.json');test=read(f)
    x=D/v/loc;d=x/'记录';request=read(x/'登记.json');seal=read(d/'receipt.json')
    assert request==test['plan'] and test['inputs']==sha(x/'登记.json')==seal['registration']
    assert not(test['score'] or request['scored'] or request['from_tray']or seal['scored'])
    assert request['start']==j and request['end']==k and request['parent']==v and request['case']==t
    assert request['program']['program']==hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert set(controller_difference(specification,specification['assembly'],request['program']))=={'finish/continuous.cpp'}
    station=f'finish/trajectory.csv.at_{j}'
    assert read(p/'manifest.json')[station]==request['inputs'][station]==sha(p/station)
    base=lines(p/'finish/trajectory.csv.forces');rows=[r for r in base if j<=int(r['index'])<=k]
    pilot_rows=[r for r in lines(d/'trace.csv.forces')if j<=int(r['index'])<=k]
    assert int(rows[0]['index'])==int(pilot_rows[0]['index'])==j and int(rows[0]['act'])==int(pilot_rows[0]['act'])==6
    start=sum(int(z['steps'])for z in base if 0<=int(z['index'])<j)
    end=start+sum(int(r['steps'])for r in rows)
    assert start==request['pre_steps']
    a=reference_rows(v,t,g/'2.f64',22,start,end)
    b=reference_rows(v,t,p/'finish/m2_steps.f64',18,start,end)
    c=pilot(v,d/'2.f64',22);e=pilot(v,d/'thread.f64',18)
    for key,new,old in [('2.f64',c,a),('thread.f64',e,b)]:
        expected=test['streams'][key]
        assert hashlib.sha256(memoryview(new)).hexdigest()==expected['sha']
        n=min(len(new),len(old))
        assert diff(new[:n],old[:n])==expected['common']>0
    m0=score_action(a,b,rows[0]);m1=score_action(c,e,pilot_rows[0])
    assert m0['start_mm']==m1['start_mm']
    logs=dict(v=v,t=t,j=j,k=k,mode=mode,source=sha(o/'整程.json'),primary=specification['root'],
        test=sha(f),station=sha(p/station),account=sha(Path(__file__)),scored=False,
        paired_until=test['streams']['2.f64']['common'],original=m0,changed=m1,
        last_action=int(pilot_rows[-1]['index']),alerts=test['alerts'],fixture_steps=test['fixture_steps'],
        reason=test['reason'],end_mm=test['depth_mm'])
    write(O/v/'握压对照'/mode/(loc.name+'.json'),logs)
    for m in [m0,m1]:
        print(t,j,np.round(m['peak_N'],2),round(max(m['mean100_N']),2),
            round(sum(m['over30_ms']),2),round(m['advance_mm'],6),round(m['turn_deg'],4),m['under_three'])
    print('prefix',logs['paired_until'],'guards',len(logs['alerts']),'plate',logs['fixture_steps'],'last',logs['last_action'])
if __name__=='__main__':
    assert __debug__
    v,t,j,k,mode=sys.argv[1:];contrast(v,t,int(j),int(k),mode)
