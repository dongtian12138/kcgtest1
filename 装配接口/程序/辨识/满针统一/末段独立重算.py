"""Check the real two-grip diagnostic and the separate optical regrasp.
No partial sequence is promoted into a whole trial. Compare every field
byte-for-byte against earlier endpoints only after integration finished.
"""
from 进度 import *
from 受力全窗 import worst
from 临界复算 import sources
from 接触扇区 import get
from 封存 import reference_rows
def evaluate():
    v='P56';t='C_L01'
    p,g,o=paths(v,t)
    x=D/v/'试段/seal_mode/C_L01_178_198';d=x/'记录'
    doc=O/v/'试段/seal_mode/C_L01_178_198.json';row=read(doc)
    angular=D/v/'同抓/seal_mode/indexed_seal/C_L01_179_186'
    trial=O/v/'同抓/seal_mode/indexed_seal/C_L01_179_186.json';veto=read(trial)
    assert row['clear3'] and not row['score'] and not row['alerts'] and not row['fixture_steps']
    assert veto['prefix']==veto['steps']and not veto['alerts']and not veto['scored']
    assert veto['entry']['program']['program']==spec('P61')['assembly']['finish/continuous.cpp']
    assert all(spec('P61')['assembly'][k]==y for k,y in veto['entry']['program']['optics'].items())
    assert sha(p/'finish/trajectory.csv.at_193')==sha(d/'trace.csv.at_193')
    hist=read(O/v/'同握抗扰/original_monotone_stop_69120_198.json')
    counts=lines(d/'trace.csv.forces')
    start=row['plan']['pre_steps']
    entry=sum(int(z['steps'])for z in counts if 0<=int(z['index'])<193)
    station=sum(int(z['steps'])for z in counts if 0<=int(z['index'])<179)
    end=sum(int(z['steps'])for z in counts if 0<=int(z['index'])<187)
    assert end-station==veto['steps']and entry+hist['complete_steps']==row['count']
    early=D/v/'抵肩窗口/original/slip_damper_0_193/记录'
    late=D/v/'抵肩窗口/original/monotone_stop_69120_198/记录'
    results={}
    for k,width,s in sources:
        m=get(v,d/k,width)
        name=g/k if k=='2.f64'else p/'finish'/('m2_steps.f64'if k=='thread.f64'else k.replace('trace','trajectory'))
        first=reference_rows(v,t,name,width,start//s,(start+entry)//s)
        tail=np.vstack([get(v,early/k,width)[:69120//s],get(v,late/k,width)])
        check=get(v,angular/'记录'/k,width)
        assert np.array_equal(first.view('u8'),m[:len(first)].view('u8')),k
        assert np.array_equal(tail.view('u8'),m[len(first):].view('u8')),k
        assert np.array_equal(check.view('u8'),m[(start+station)//s-start//s:(start+end)//s-start//s].view('u8')),k
        results[k]=dict(prefix=len(first),terminal=len(tail),optical=len(check),total=len(m),
            digest=hashlib.sha256(memoryview(m)).hexdigest())
    S=raw(d/'thread.f64',18)if (d/'thread.f64').is_file()else get(v,d/'thread.f64',18)
    A=get(v,d/'2.f64',22)
    assert len(S)==len(A)==row['count']and (S[:,13]==128).all()
    held=S[-23040:]
    assert (held[:,[9,10,14]]>0.).all() and not A[-23040:,[4,10,16,9,15,21]].any()
    depart=lines(d/'trace.csv.departure')[-1];assert depart['observed']=='CLEAR'
    result=dict(from_tray=False,scored=False,source=sha(doc),diagnostic=sha(trial),early_steps=entry,steps=len(S),
          diagnostic_controller=row['plan']['program']['program'],regrasp_controller=veto['entry']['program']['program'],
          j193_entry=sha(d/'trace.csv.at_193'),angular_observations=[json.loads(x)for x in (angular/'记录/camera/band.jsonl').read_text().splitlines()],
          channels=results,withdrawal_mm=float(depart['withdrawal_mm']),peak_N=A[:,[19,13,7]].max(0).tolist(),
          maxmean100_N=[worst(q,100)[0]for q in A[:,[19,13,7]].T],min_pin_pairs=int(S[:,13].min()),
          min_thread_N=held[:,9].min(),min_seat_N=held[:,10].min(),last_depth_mm=S[-1,16],
          script=sha(Path(__file__)))
    write(O/'P61/从首次接近密封到撤手.json',result)
    print('diagnostic',entry,len(S),results['2.f64']['optical'],np.round(result['peak_N'],3),round(result['min_seat_N'],3))
if __name__=='__main__':assert __debug__;evaluate()
