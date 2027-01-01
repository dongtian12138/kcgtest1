"""Paired closed-loop pressure checks. Compare measured work, retained
contact, fixture, finger impulses and first measurement divergence. Neither
a pressure replay nor the application's departure score is synthesized."""
from 进度 import *
from 试段 import control
from 临界复算 import sources
from 接触扇区 import get
from 起点与独立整程 import diff
from 受力全窗 import worst
from 测功随载 import budget
def pair(v,t,old,new,j):
    base=D/v/old;root=D/v/new
    input_a=read(base/'登记.json');input_b=read(root/'登记.json')
    origin=O/v/(old+'.json');ref=O/v/(new+'.json');a=read(origin);b=read(ref)
    assert not input_a['scored']and not input_b['scored']and not b['scored']and not a.get('scored',a.get('score'))
    assert b['entry']==input_b and b['receipt']==sha(root/'记录/receipt.json')
    assert input_b['case']==t and input_b['locked']==sha(base/'登记.json')
    before=control(v,input_b['source_mode']);after=control(v,input_b['candidate'])
    assert after==budget(before)
    assert input_a.get('program',input_a.get('assembly'))['program']==hashlib.sha256(before.encode()).hexdigest()
    assert input_b['program']['program']==hashlib.sha256(after.encode()).hexdigest()
    p=base/'记录';q=root/'记录'
    for suffix in ('','.ctrl'):
        assert input_b['signals'][f'finish/trajectory.csv.at_{j-1}'+suffix]==sha(p/f'trace.csv.rest_{j-1}{suffix}')
    rows=[x for x in lines(p/'trace.csv.forces')if int(x['index'])>=0]
    skip=sum(int(r['steps'])for r in rows if int(r['index'])<j-1)
    test=lines(q/'trace.csv.forces');assert test[0]==next(x for x in rows if int(x['index'])==j-1)
    assert int(test[1]['index'])==j and int(test[1]['act'])==5
    n=int(test[0]['steps']);matched={}
    g0=get(v,p/'trace.csv.guard',78);g=get(v,q/'trace.csv.guard',78)
    k=int(np.searchsorted(g0[:,0],g[0,0]))
    for name,width,step in sources:
        original=get(v,p/name,width);trial=get(v,q/name,width)
        assert hashlib.sha256(original).hexdigest()==a['streams'][name]['sha']
        common=diff(original[skip if step==1 else k:],trial)
        assert common>=n//step
        matched[name]=dict(stride=step,rows=common,sha=hashlib.sha256(trial).hexdigest())
    decision=next(h for h in lines(p/'trace.csv.qualification')if int(h['turn'])==j-2)
    assert decision['current']=='1'
    def record(d,offset):
        meter=get(v,d/'2.f64',22);thread=get(v,d/'thread.f64',18)
        readings=lines(d/'trace.csv.forces');body=next(x for x in readings if int(x['index'])==j)
        region=slice(offset,offset+int(body['steps']))
        y=meter[region];w=thread[region];f=y[:,[19,13,7]]
        assert len(f)==len(w)==int(body['steps'])and len(f)>=768
        pulse=next(x for x in lines(d/'trace.csv.reserve')if int(x['index'])==j)
        witness=next(x for x in lines(d/'trace.csv.transfer_state')if int(x['index'])==j+1)
        required=(float(pulse['arm_roll_deg'])+.20)*np.pi/180.*float(decision['reference_Nm'])
        net=float(pulse['net_work_J'])
        plate=(y[:,[21,15,9]]>0).any(1)
        alerts=[r for r in lines(d/'trace.csv.events')if int(r['event'])>0 and int(r['index'])in (j-1,j,j+1)]
        good=bool(pulse['active']=='1'and pulse['valid']=='1'and net>required and
              witness['new_ready']=='1'and witness['alarm']=='0'and not alerts and not plate.any()and
              (w[:,13]==128).all()and (w[:,9:11]>0).all()and not (d/'cable_hand.f64').stat().st_size)
        return dict(pulse_index=j,peak_N=f.max(0).tolist(),peak100_N=[float(worst(x,100)[0])for x in f.T],
          duty30_ms=float((f>30.).any(1).sum()/7.68),over30_Ns=float(np.maximum(0.,f-30.).sum()/7680.),
          work_mJ=net*1000.,required_mJ=required*1000.,margin_mJ=1000*(net-required),
          transfer=witness['new_ready']=='1',test_valid=pulse['valid']=='1',plate=int(plate.sum()),
          contact_min_N=float(w[:,10].min()),pairs_min=int(w[:,13].min()),alerts=len(alerts),passed_local=good)
    original=record(p,skip+n);alt=record(q,n)
    assert original['passed_local'] and abs(original['work_mJ']*.001-float(decision['actual_work_J']))<1.e-10
    out=dict(station=t,score=False,full_run=False,reader=sha(Path(__file__)),version=v,original=original,alternative=alt,
              old_source=sha(origin),new_source=sha(ref),streams=matched,from_action=j-1)
    write(O/v/('剩余做功-'+t+'.json'),out)
    for label,r in [('base',original),('trial',alt)]:print(t,label,r['passed_local'],np.round([max(r['peak_N']),max(r['peak100_N']),r['duty30_ms'],r['margin_mJ']],3),r['plate'],r['alerts'])
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='ground':pair('P69','C_L01','试段/support_effort/C_L01_193_198','同抓/support_effort/work_after_support/C_L01_194_196',195)
    elif sys.argv[1]=='orbit':pair('P70','C_L19','接续试段/lead_guard/C_L19_179_228','同抓/lead_guard/work_after_lead/C_L19_209_211',210)
    else:raise ValueError('ground or orbit')
