"""Read-only checks of independent hold diagnostics. These records
describe only a loaded-contact window, never from-tray assembly outcomes.
Multiple trials under the same material are kept separate.
"""
from 进度 import *
from 接触扇区 import get
from 受力全窗 import worst
def evaluate(v,key,name):
    folder=D/v/key;d=folder/'记录';p=O/v/(key+'.json')
    if not p.exists():return
    q=read(p);receipt=read(folder/'登记.json')
    if not (d/'run.json').is_file():return
    assert not read(d/'run.json')['warnings']
    if key.startswith('旋进快窗'):
        assert not q['scored'] and q['registration']==sha(folder/'登记.json')
        ledger=q['signals'];stamp='sha'
        point=q['start']
        seed=folder.parent.name
        control=receipt['mode']
        instrument=read(D/v/'短测库'/control/'build.json')
        driver=receipt['program']['driver'];assert driver==instrument['program']
        reg=instrument.get('regulator',spec(v)['assembly']['control/load_guard.hpp'])
    else:
        assert not q['graded']and q['record']==sha(folder/'登记.json')
        ledger=q['streams'];stamp='raw';point=receipt['origin'];seed=folder.parent.name
        driver=receipt['program']['driver'];reg=spec(v)['assembly']['control/load_guard.hpp']
    f=get(v,d/'2.f64',22);h=get(v,d/'thread.f64',18)
    assert len(f)==len(h) and len(h)==q['steps']
    assert all(hashlib.sha256(memoryview(x)).hexdigest()==ledger[k][stamp]for x,k in [(f,'2.f64'),(h,'thread.f64')])
    a=lines(d/'trace.csv.qualification');leave=lines(d/'trace.csv.regrasp')
    armed=lines(d/'trace.csv.reserve');depart=lines(d/'trace.csv.departure')
    dropped=lines(d/'trace.csv.events');segments=lines(d/'trace.csv.forces')
    assert a and leave and len(leave)==1 and len(a)==1
    permit=bool(int(leave[0]['release']))
    proof=a[0];test=armed[0];work=float(proof['actual_work_J']);demand=float(proof['required_J'])
    approach=float(proof['approach_peak_Nm']);pulse=float(proof['pulse_peak_Nm'])
    witness=float(proof['required_Nm']);energy=bool(int(proof['above_work']))
    if int(test['active']):assert abs(float(test['net_work_J'])-work)<1e-12
    clear=bool(depart and depart[-1]['observed']=='CLEAR' and int(depart[-1]['packets'])==720 and float(depart[-1]['withdrawal_mm'])>=39.)
    if permit:
        assert bool(int(proof['current'])) and int(leave[0]['views'])==1 and int(proof['challenge_n'])==600
        assert energy and work>demand and max(approach,pulse)>witness and float(proof['balanced_capacity'])>=.55
    seen=segments[-1]['index']=='-1' and int(segments[-1]['steps'])==23040
    if permit and seen:
        stable=bool((h[-23040:,9:11]>0).all() and (h[-23040:,13]==128).all() and (h[-23040:,14]>0).all()
            and not f[-23040:,[4,10,16,9,15,21]].any())
    else:stable=False
    ok=bool(permit and clear and stable and not dropped and not f[:,[9,15,21]].any() and (h[:,13]==128).all())
    start=receipt.get('offset',0)
    F=f[:,[19,13,7]]
    r=dict(v=v,path=key,method=name,grasp=seed,record=sha(p),independent_assembly=False,point=point,activation=start,
        control=driver,governor=reg,window=len(f),scored=False,permit=permit,clear=clear,held3=ok,
        shoulder_min_N=h[-23040:,10].min() if ok else None,thread_min_N=h[-23040:,9].min() if ok else None,
        shoulder_end_N=h[-1,10],max_stop_N=h[:,10].max(),depth_mm=h[-1,16],active_pairs=int(h[:,13].min()),
        observed=approach,pulse=pulse,minimum=witness,work_mJ=work*1e3,minimum_mJ=demand*1e3,actual_test=int(test['active']),
        margin_mJ=(work-demand)*1e3 if int(test['active']) else None,events=dropped,
        local_peak_N=F.max(0).tolist(),max100_N=[worst(x,100)[0]for x in F.T])
    print(v,name,ok,len(f),np.round([max(approach,pulse),work*1000,demand*1000,h[-1,10]],4),len(dropped))
    return r
def run():
    specs=[
       ('P55','旋进快窗/C_L05_193_monotone_stop+support_view/'+x+'_88320_198',x)
        for x in ('steady_hold','steady_profile','filtered_profile')]
    specs+=[('P56','抵肩窗口/'+start+'/'+x+'_69120_198',start+' '+x)
             for start in ('near','original') for x in ('monotone_stop','steady_hold','filtered_profile','filtered_return')]
    specs+=[('P57','旋进快窗/C_L13_238_continuous_drive+flank_span+indexed_span/'+m+'_42240_243',m)
        for m in ('grip_work','governed','indexed_hold')]
    good=[r for r in (evaluate(*a)for a in specs) if r]
    write(O/'视觉落指/测功与释放.json',dict(ungraded=True,window_not_whole_grip=True,items=good,script=sha(Path(__file__))))
if __name__=='__main__':assert __debug__;run()
