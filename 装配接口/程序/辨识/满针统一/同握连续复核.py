"""Validate same-grip onset, torque proof, true release and measured force.
Keep earlier high-rate segments out of any score. No online control reads this file."""
from 进度 import *
from 临界复算 import sources
from 受力全窗 import worst
def check(which,method='monotone_stop',v='P56',offset=69120,end=198):
    root=D/v/'抵肩窗口'/which;ledger=O/v/'抵肩窗口'/which
    key=f'{method}_{offset}_{end}';ref='slip_damper_0_193';common=f'slip_damper_{offset}_193'
    x=root/key/'记录';base=root/ref/'记录'
    a=read(ledger/(key+'.json'));e=read(ledger/(ref+'.json'))
    assert not a['graded'] and e['equal'] and read(ledger/(common+'.json'))['equal']
    meta=read(x.parent/'登记.json')
    assert meta['origin']==read(base.parent/'登记.json')['origin'] and a['record']==sha(x.parent/'登记.json')
    assert all(e['state'][f.name]==sha(f)for f in base.glob(f'trace.csv.dynamic_{offset}*'))
    stats={};peaks=[];assembled={}
    for name,w,s in sources:
        b=raw(base/name,w);c=raw(x/name,w)
        assert sha(base/name)==e['streams'][name]['raw'] and sha(x/name)==a['streams'][name]['raw']
        equal=a['streams'][name]['n']
        assert equal>0 and np.array_equal(c[:equal].view('u8'),b[offset//s:offset//s+equal].view('u8'))
        stats[name]=dict(station=offset//s,unchanged_rows=equal,rows=len(c),file=sha(x/name))
        if name in ('2.f64','thread.f64','trace.csv.guard','trace.csv.sensing'):
            assembled[name]=np.vstack([b[:offset//s],c])
    y=assembled['2.f64'];h=assembled['thread.f64'];s=assembled['trace.csv.sensing'];g=assembled['trace.csv.guard']
    assert np.array_equal(s[:,:2],g[:,:2]) and np.all(np.diff(g[:,0])==32)
    assert len(y)==len(h)==offset+sum(int(w['steps'])for w in lines(x/'trace.csv.forces')if int(w['index'])>=0)
    grips=y[:,[19,13,7]];pin=int(h[:,13].min())
    ind=np.flatnonzero(h[:,10]>0)
    first=int(ind[0])if len(ind)else -1
    q=lines(x/'trace.csv.qualification');evidence=lines(x/'trace.csv.regrasp');d=lines(x/'trace.csv.departure')
    proof=bool(q and int(q[-1]['challenge_n'])==600 and float(q[-1]['actual_work_J'])>float(q[-1]['required_J'])
               and int(q[-1]['above_work']) and int(q[-1]['eligible']) and float(q[-1]['balanced_capacity'])>=.55)
    clear=bool(d and int(d[-1]['packets'])==720 and d[-1]['observed']=='CLEAR'and float(d[-1]['withdrawal_mm'])>=39.)
    held=bool(a['hold'] and first>=0 and clear and proof and not a['tip'] and pin==128 and not y[-23040:,[4,10,16,9,15,21]].any()
             and h[-23040:,9:11].min()>0. and h[-23040:,14].min()>0. and not y[:,[9,15,21]].any())
    result=dict(case='C_L01',checkpoint=which,method=method,station=meta['origin'],observer=sha(Path(__file__)),score=False,
       diagnostic_grip=held,receipt=sha(ledger/(key+'.json')),drive=meta['program']['driver'],
       independent_from_tray=False,torque=proof,clear=clear,channels=stats,first_stop=first+1 if first>=0 else None,
       loaded_min=pin,complete_steps=len(y),terminal=h[-1,16],peak_N=grips.max(0).tolist(),
       peak100=[worst(x,100)[0]for x in grips.T],branch_peak=a['peaks'],hold_shoulder=h[-23040:,10].min()if held else None,
       hold_thread=h[-23040:,9].min()if held else None,over_30_ms=(np.count_nonzero(grips>30.,axis=0)/7.68).tolist(),
       final_proof=q[-1] if q else None,votes=evidence,alarms=a['tip'],motion=a['motion'])
    write(O/v/'同握抗扰'/f'{which}_{method}_{offset}_{end}.json',result)
    print(which,method,held,len(y),np.round(result['peak_N'],3),np.round(result['peak100'],3),result['hold_shoulder'])
if __name__=='__main__':assert __debug__;check(*sys.argv[1:])
