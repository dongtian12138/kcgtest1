"""Identify the last risk packet and post-loss motion. This is a review
of filtered measurements, not a new detection source for the live law.
Use physical forces only after the measured stop has been identified."""
from 进度 import *
from 封存 import sample
from 接触扇区 import get
from 起点与独立整程 import diff
import csv
def check(v,t):
    p,_,o=paths(v,t);f=p/'finish'
    g=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    a=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
    assert len(g)==len(a) and np.array_equal(a[:,0],g[:,0])
    table=read(f/'request.json')['actions'];result=[]
    force={int(r['index']):r for r in lines(f/'trajectory.csv.forces')}
    decisions={int(r['turn']):r for r in lines(f/'trajectory.csv.qualification')}
    for r in lines(f/'trajectory.csv.lock'):
        j=int(r['index']);u=decisions.get(j)
        if not u or int(u['approach_n'])<24 or int(r['exit'])!=6:continue
        # Exclude high-torque tests with the separate one-tick stop.
        if float(u['approach_peak_Nm'])>=float(u['required_Nm']):continue
        z=a[a[:,1]==j];x=g[g[:,1]==j];idx=int(np.searchsorted(a[:,0],z[0,0]))
        if not x[0,7]:continue
        q=int(force[j]['steps']);period=min(4*.045,table[j][8])
        lag=math.ceil(period*7680-1.e-9)
        timestamp=int(r['step'])-lag
        k=int(np.searchsorted(z[:,0],timestamp))
        # A trigger derived from a delivered observation is exactly on the
        # packet clock. Other stops stay labelled as neighbouring readings.
        assert k>=23 and k<len(z) and len(z)==len(x)
        fz=z[k-23:k+1,2];m=z[k-23:k+1,3]
        A=float(fz.mean()-fz[-1]);B=float(m.mean()-m[-1])
        sf=float(r['sigma_N']);sm=float(r['sigma_Nm']);bound=3*math.sqrt(2.)
        result.append(dict(version=v,trial=t,turn=j,brake_s=period,block_end=int(r['step']),
          packet=int(z[k,0]),difference_steps=int(z[k,0])-timestamp,age_s=float(x[k,3]),
          axial_drop_N=A,moment_drop_Nm=B,minimum_N=bound*sf,minimum_Nm=bound*sm,
          joint_drop=bool(A>bound*sf and B>bound*sm),remaining_command_deg=float(z[k,10]-z[-1,10]),
          moment_now_Nm=float(m[-1]-float(r['open_Nm'])),moment_mean_Nm=float(m.mean()-float(r['open_Nm'])),
          torque_reference_Nm=float(u['reference_Nm']),coast_max_N=float(g[g[:,1]==j+1,58:61].max()),
          actual_before_mm=float(force[j]['depth0']),actual_after_mm=float(force[j]['depth1'])))
    return result
def compare(v,t,j,candidates):
    p,g,o=paths(v,t);f=p/'finish';z=read(o/'整程.json');assert z['trial']==t
    ex=next(e for e in check(v,t) if e['turn']==j)
    origin=next(r for r in lines(f/'trajectory.csv.events')if int(r['index'])==j+1 and int(r['event'])>0)
    event=int(origin['step']);trigger=ex['packet']
    a=sample(v,t,'主试/finish/trajectory.csv.guard',78)
    s=sample(v,t,'主试/finish/trajectory.csv.sensing',14)
    f0=sample(v,t,'监测/2.f64',22)
    j0=int(np.flatnonzero(a[:,0]==trigger)[0]);k0=int(np.flatnonzero(a[:,0]==event)[0])
    cut=[q for q in lines(f/'trajectory.csv.forces')if int(q['index'])>=0 and int(q['index'])<j]
    n=sum(int(q['steps'])for q in cut)
    assert ex['difference_steps']==0 and ex['joint_drop'] and trigger-n>768
    assert int(a[j0,1])==j and int(a[k0,1])==j+1 and a[k0,71]==2 and np.all(a[k0-3:k0+1,58:61].max(1)>30.)
    def summary(b,d,c,k):
        w=d[d[:,1]==j];m=c[c[:,1]==j]
        q=next(q for q in k if int(q['index'])==j)
        gate=d[(d[:,1]==j+1)]
        view=c[c[:,0]==trigger];assert view.shape==(1,14)
        total=sum(int(r['steps'])for r in k if int(r['index'])in(j,j+1))
        return dict(n=total,advance_mm=float(q['depth1'])-float(q['depth0']),
          ring_deg=math.degrees(float(q['spin1'])-float(q['spin0'])),
          command_after_deg=float(view[0,10]-m[-1,10]),arm_deg=math.degrees(w[0,30]-w[-1,30]),
          peak_N=b[:total,[19,13,7]].max(0).tolist(),at_alarm_time_N=b[event-n-1,[19,13,7]].tolist(),
          coast_risk_N=gate[:,58:61].max(0)[::-1].tolist(),alerts_count=int((gate[:,71]>0).sum()))
    rows=lines(f/'trajectory.csv.forces');base=summary(f0[n:],a,s,rows);tests={}
    for name in candidates:
        l=Path('试段')/name/f'{t}_{j}_{j+5}'
        q=D/v/l/'记录';receipt=read((O/v/l).with_suffix('.json'));sec=read(q.parent/'登记.json')
        assert receipt['plan']==sec and not sec['scored'] and not sec['from_tray']
        assert sec['pre_steps']==n and receipt['inputs']==sha(q.parent/'登记.json')
        def verified(key,width):
            x=get(v,q/key,width)
            assert hashlib.sha256(x).hexdigest()==receipt['streams'][key]['sha'];return x
        b=verified('2.f64',22);d=verified('trace.csv.guard',78);c=verified('trace.csv.sensing',14)
        common=diff(f0[n:],b)
        assert common==receipt['streams']['2.f64']['common'] and common>=trigger-n
        rec=summary(b,d,c,lines(q/'trace.csv.forces'))
        rec.update(prefix=common,guard=int((d[:,71]>0).sum()),signature=sec['program']['program'],ledger=sha((O/v/l).with_suffix('.json')))
        tests[name]=rec
    return dict(baseline=base,proof=sha(o/'整程.json'),measured=ex,at=event,
        coast_ms=(event-ex['block_end'])/7.68,trigger_to_event_ms=(event-trigger)/7.68,tests=tests,scored=False)
def run(modes):
    allrows=[]
    for source,key in [('P69','C_L'+n)for n in ('01','05','09','13','17')]+[('P70','C_L'+n)for n in ('03','11','19')]:
        allrows+=check(source,key)
    path=O/'P70/制动时刻核对.csv'
    with path.open('w',newline='',encoding='utf-8-sig')as f:
        a=csv.DictWriter(f,fieldnames=list(allrows[0]),lineterminator='\n')
        a.writeheader();a.writerows(allrows)
    evidence=compare('P70','C_L11',178,modes)
    evidence.update(scan=sha(path),reader=sha(Path(__file__)))
    write(O/'P70/腕矩与轴力下降.json',evidence)
    print('samples',len(allrows),'coincident',[(r['trial'],r['turn'])for r in allrows if r['joint_drop']])
    for name,r in [('base',evidence['baseline']),*evidence['tests'].items()]:
        print(name,np.round([r['advance_mm'],r['ring_deg'],r['command_after_deg'],*r['peak_N'],*r['coast_risk_N']],4),r['alerts_count'])
if __name__=='__main__':assert __debug__;run(sys.argv[1:])
