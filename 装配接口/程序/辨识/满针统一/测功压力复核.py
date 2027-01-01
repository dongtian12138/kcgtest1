"""Isolate the *falling* half of the existing squeeze envelope. No
motion or acceptance credit. Reject an apparent reduction if it merely
lost contact while probing, reduced work below the original gate,
or failed the very next load-transfer check.
"""
from 退腕同源 import *
from 测功节奏 import unwind
from 受力全窗 import worst
def comparison(v,baseline):
    name=Path(baseline)
    t,j0,j2=name.name.rsplit('_',2);j0=int(j0);j2=int(j2)
    tag=name.parent.parent/'probe_fall_rebound_lift'/f'{t}_{j0}_{j2-2}'
    ref=O/v/(baseline+'.json');test=O/v/tag.with_suffix('.json')
    if not test.exists():return
    b=read(ref);c=read(test)
    assert not b['scored']and not c['scored']and not b['entry']['scored']and not c['entry']['scored']
    for k in ('signals','at','case','start','locked','reversed_before'):assert c['entry'][k]==b['entry'][k]
    old=b['entry']['program'];new=c['entry']['program']
    assert identity(v,old)==registered('P66')and old['regulator']==new['regulator'] and old['optics']==new['optics']
    assert new['program']==hashlib.sha256(unwind((cmodel('P66')/'finish/continuous.cpp').read_text()).encode()).hexdigest()
    orig=D/v/name/'记录';alt=D/v/tag/'记录'
    def source(q,z):
        assert sha(q/'receipt.json')==z['receipt']and sha(q.parent/'登记.json')==read(q/'receipt.json')['registration']
        assert not read(q/'run.json')['warnings']
        return lines(q/'trace.csv.forces')
    r=source(orig,b);s=source(alt,c)
    assert r[0]==s[0] and int(s[0]['index'])==j0 and int(s[1]['index'])==j0+1
    n=int(s[0]['steps'])
    matched={}
    for key,width,dt in sources:
        l=get(v,orig/key,width);f=get(v,alt/key,width)
        m=diff(l,f);assert m>=(n+7680)//dt-1
        matched[key]=dict(first=m,total=len(f),stride=dt)
    q,=lines(orig/'trace.csv.qualification')
    assert q['current']=='1'
    def data(d,r,z):
        pulses=lines(d/'trace.csv.reserve')
        if not pulses:return dict(valid=False,reason='no measurement')
        pulse,=pulses
        f=get(v,d/'2.f64',22);h=get(v,d/'thread.f64',18)
        interval=slice(n,n+int(r[1]['steps']))
        src=f[interval][:,[19,13,7]]
        live=h[interval]
        assert len(src)>768 and len(src)==len(live)
        rec=lines(d/'trace.csv.transfer_state')
        need=(float(pulse['arm_roll_deg'])+.20)*np.pi/180.*float(q['reference_Nm'])
        measured=float(pulse['net_work_J'])
        clear=bool(len(rec)==1 and rec[0]['new_ready']=='1'and rec[0]['alarm']=='0')
        mask=audit(v,d,f,z);valid=bool(pulse['active']=='1'and pulse['valid']=='1' and clear and
            measured>need and (live[:,13]==128).all() and (live[:,9:11]>0.).all()and
            not mask['veto']and not mask['alerts_count'])
        return dict(valid=valid,measurement=pulse,transfer=clear,instant_N=src.max(0).tolist(),mean100_N=[worst(x,100)[0]for x in src.T],
               excess_ms=np.count_nonzero(src.max(1)>30.)/7.68,minimum_seat_N=live[:,10].min(),min_pin=int(live[:,13].min()),
               work_mJ=1000*measured,required_mJ=1000*need,reserve_mJ=1000*(measured-need),
               flange=mask['fixture_steps'],wire=mask['wire_rows'],alarms=mask['alerts_count'])
    a=data(orig,r,b);z=data(alt,s,c)
    assert a['valid']and abs(.001*a['required_mJ']-float(q['required_J']))<1.e-10
    print(t,round(max(a['instant_N']),3),round(max(z.get('instant_N',[0.])),3),round(z.get('reserve_mJ',0.),3),z['valid'])
    return dict(v=v,t=t,turn=j0-1,reference=sha(ref),variation=sha(test),common=matched,unscored=True,baseline=a,comparison=z)
def report():
    rows=[z for z in (comparison(v,s)for v,p,s in previous())if z]
    if rows:
        write(O/'视觉落指/测功降压.json',dict(source=sha(Path(__file__)),control=sha(HERE/'测功节奏.py'),short_only=True,results=rows))
if __name__=='__main__':assert __debug__;report()
