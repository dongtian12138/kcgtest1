"""Read the same grip with and without a second load-sharing trigger.
The delivered estimate, actual per-step forces and the independent
supervisor are distinct. A protective retreat is not a success."""
from 进度 import *
from 封存 import reference_rows
from 起扣复现 import pilot
from 试段 import control
from 起点与独立整程 import diff

def trial(v,t,j):
    p,g,o=paths(v,t);x=read(o/'整程.json')
    name='individual_risk';rel=Path('试段')/name/f'{t}_{j}_{j+5}'
    root=D/v/rel;d=root/'记录';report=O/v/rel.with_suffix('.json');z=read(report);reg=read(root/'登记.json')
    assert z['plan']==reg and not z['score'] and not reg['from_tray'] and reg['case']==t
    assert reg['inputs'][f'finish/trajectory.csv.at_{j}']==read(p/'manifest.json')[f'finish/trajectory.csv.at_{j}']
    assert reg['program']['program']==hashlib.sha256(control(v,name).encode()).hexdigest()
    assert 'isolated_contact'not in reg['program']and 'regulator'not in reg['program']
    gate=O/'P76/均载门控'/f'{t}_{j}.json';observed=read(gate)
    assert observed['j']==j and observed['t']==t and observed['additional']>0
    old=p/'finish/trajectory.csv'
    native=lines(Path(str(old)+'.forces'))
    candidate=lines(d/'trace.csv.forces')
    stamp=int(reg['pre_steps'])
    assert stamp==sum(int(r['steps'])for r in native if 0<=int(r['index'])<j)
    def pos(rows):return [a for a in rows if j<=int(a['index'])<=j+5]
    def summarize(alt):
        rows=pos(candidate if alt else native);n=sum(int(q['steps'])for q in rows)
        grip=int(rows[0]['steps']);assert int(rows[0]['index'])==j
        def signal(key,src,w,k):
            start=stamp//k;stop=(stamp+n)//k
            if not alt:return reference_rows(v,t,src,w,start,stop)
            q=pilot(v,d/key,w)
            assert hashlib.sha256(q).hexdigest()==z['streams'][key]['sha']
            return q[:stop-start]
        a=signal('2.f64',g/'2.f64',22,1);b=signal('trace.csv.guard',Path(str(old)+'.guard'),78,32)
        h=signal('thread.f64',p/'finish/m2_steps.f64',18,1)
        assert len(a)==len(h)==n
        u=a[:grip,[19,13,7]]
        mx=u.max(1);i=int(mx.argmax());force=mx[i]
        c=np.cumsum(np.vstack([np.zeros(3),u]),axis=0)
        top=((c[768:]-c[:-768])/768).max(0)
        trip=np.flatnonzero(b[:,71]>0)
        count=int((u>30.).sum())
        r=rows[0];angles=float(np.degrees(float(r['spin1'])-float(r['spin0'])))
        data=dict(start=j,end=int(rows[-1]['index']),turn_steps=grip,peak_N=u.max(0).tolist(),peak100_N=top.tolist(),
              max_risk_N=b[b[:,1]==j,58:61].max(0)[::-1].tolist(),steps_above_30_N=count,
              cumulative_above_30_ms=count/7.68,excess_Ns=float(np.maximum(0.,u-30).sum()/7680),
              peak_step=stamp+i+1,same_step_N=u[i].tolist(),spread_at_peak_N=float(np.ptp(u[i])),
              remaining_to_end_steps=grip-i-1,grip_mm=float(h[grip-1,16]),mm=float(h[-1,16]),
              advance_mm=float(r['depth1'])-float(r['depth0']),ring_deg=angles,
              alarms=[dict(j=int(b[q,1]),event=int(b[q,71]),step=int(b[q,0]))for q in trip],
              full_segment_peak_N=a[:,[19,13,7]].max(0).tolist(),flange_N=float(a[:,[21,15,9]].max()),
              max_seat_N=float(h[:,10].max()),end_seat_N=float(h[-1,10]),end_pairs=int(h[-1,13]))
        return data,b,a
    original,grip,force=summarize(False);changed,grip2,force2=summarize(True)
    n=diff(force,force2);m=diff(grip,grip2)
    assert z['streams']['2.f64']['common']>=n and z['streams']['trace.csv.guard']['common']>=m
    a=int(observed['first_additional']['step'])
    assert stamp+n>=a-1 and m*32+stamp>=a-32
    data=dict(t=t,v=v,score=False,reference=sha(o/'整程.json'),candidate=sha(report),activation=sha(gate),reader=sha(Path(__file__)),
           from_tray=False,first_added=a,stamp=stamp,prefix_physics=n,prefix_packets=m,previous=original,modified=changed)
    write(O/v/'偏载均载'/f'{t}_{j}.json',data)
    print(t,j,'first extra request',a,'first altered force',n+stamp+1)
    for r in (original,changed):print(r['alarms'],np.round(r['peak_N'],3),round(max(r['peak100_N']),3),round(r['cumulative_above_30_ms'],3),round(r['advance_mm'],6),round(r['ring_deg'],3),round(r['end_seat_N'],3))
if __name__=='__main__':assert __debug__;trial(sys.argv[1],sys.argv[2],int(sys.argv[3]))
