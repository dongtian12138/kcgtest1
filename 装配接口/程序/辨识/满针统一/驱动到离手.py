"""Pressure variant from a sealed drive station through a *prospective*
release. All single-action comparisons use the native boundaries and the
same three axes of measurement. Never turn a bounded trial into a pass."""
from 进度 import *
from 试段 import points,control
from 接触扇区 import get
from 控制身份 import identity
from 测功随载 import budget
def analyze(v,t,j,mode='work_after_lead'):
    root,d,x=points(v,t,j,j+5,mode);p,_,o=paths(v,t);a=read(x);b=read(root/'登记.json')
    assert not a['score'] and not b['scored'] and not b['from_tray']
    assert read(d/'receipt.json')['registration']==sha(root/'登记.json')==a['inputs']and b==a['plan']
    assert b['case']==t and b['start']==j and len(a['streams'])==6
    assert control(v,mode)==budget(control('P72','exact'))
    assert hashlib.sha256(control(v,mode).encode()).hexdigest()==b['program']['program']
    assert sha(p/'finish'/f'trajectory.csv.at_{j}')==b['inputs'][f'finish/trajectory.csv.at_{j}']
    z=read(o/'整程.json');assert z['record']==sha(p/'result.json')and z['short_verified']
    report=o/'接触分解.json'
    orig=read(report)['records'];actual=lines(p/'finish/trajectory.csv.forces')
    draft=lines(d/'trace.csv.forces')
    # Hold and motion before the pressure test must remain identical.
    m,w=[int(i['steps'])for i in draft[:2]];n=m+w
    assert [int(i['index']) for i in draft[:3]]==[j,j+1,j+2]
    assert [u for u in actual if int(u['index'])in(j,j+1)]==draft[:2]
    assert a['streams']['2.f64']['common']>=n
    def actions(rows):
        y=[r for r in rows if r['index']in (j,j+2)];assert len(y)==2
        return [dict(index=h['index'],drive=h['mode']==6,finger_N=h['hand_peak_N'],mean100_N=h['hand_100ms_N'],
                  torque_100ms_Nm=h['torque100_Nm'],threshold_ms=h['over30_ms'],body_end_mm=h['depth_mm'])for h in y]
    base=actions(orig);candidate=actions(a['turns'])
    # blocks() needs a previous pose to locate a contact. The first
    # row of an isolated replay thus has no matching predecessor, while
    # the full run does. Keep byte equality on raw meters through the
    # entire drive and stop. Compare the moving-sum summaries separately.
    for key in ('2.f64','thread.f64','trace.csv.poses','trace.csv.mesh'):
        assert a['streams'][key]['common']>=n,key
    prec=[]
    for k in base[0]:
        lhs=np.array(base[0][k],float);rhs=np.array(candidate[0][k],float)
        prec.append(float(np.max(np.abs(lhs-rhs))))
        assert np.allclose(lhs,rhs,rtol=0.,atol=1.e-9),(k,lhs,rhs)
    summary_delta=max(prec)
    def pulse(h):
        r=next(k for k in lines(Path(str(h)+'.qualification'))if int(k['turn'])==j)
        m=next(k for k in lines(Path(str(h)+'.reserve'))if int(k['turn'])==j)
        u=next(k for k in lines(Path(str(h)+'.transfer_state'))if int(k['index'])==j+3)
        assert math.isclose(float(r['actual_work_J']),float(m['net_work_J']),abs_tol=1.e-11)
        return dict(work_mJ=1000*float(r['actual_work_J']),required_mJ=1000*float(r['required_J']),
          full=int(m['valid'])>0,unloaded=int(u['new_ready'])>0,passed_gate=int(r['current'])>0)
    original=pulse(p/'finish/trajectory.csv');new=pulse(d/'trace.csv')
    h=get(v,d/'thread.f64',18);b0=get(v,d/'2.f64',22)
    assert len(h)==len(b0)==a['count'] and len(h)==sum(int(i['steps'])for i in draft if int(i['index'])>=0)
    assert all(hashlib.sha256(g).hexdigest()==a['streams'][name]['sha']for name,g in [('thread.f64',h),('2.f64',b0)])
    flange=int((b0[:,[9,15,21]]>0).any(1).sum());assert flange==a['fixture_steps']
    clean=not (d/'cable_hand.f64').stat().st_size
    minstop=float(h[-23040:,10].min())if a['clear3']else None
    evidence=dict(formal=False,v=v,t=t,mode=mode,step=j,reader=sha(Path(__file__)),
       drive_stat_max_abs_delta=summary_delta,entry=sha(o/'整程.json'),analysis=sha(report),test=sha(x),same_first_steps=a['streams']['2.f64']['common'],
       driver=identity(v,b['program']),base=base,proposal=candidate,load=original,trial=new,
       clear_last3=a['clear3'],stop_min_N=minstop,events=a['alerts'],plate_steps=flange,no_hand_wire=clean,
       physical_completion=bool(a['clear3']and not a['alerts']and not flange and clean and new['unloaded']and new['passed_gate']))
    write(O/v/('测功至离手-'+t+'.json'),evidence)
    print(t,'ungraded',n,a['streams']['2.f64']['common'],np.round([max(base[1]['finger_N']),max(candidate[1]['finger_N']),max(base[1]['mean100_N']),max(candidate[1]['mean100_N']),new['work_mJ']-new['required_mJ']],3),evidence['physical_completion'],flange,minstop)
if __name__=='__main__':assert __debug__;analyze(sys.argv[1],sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
