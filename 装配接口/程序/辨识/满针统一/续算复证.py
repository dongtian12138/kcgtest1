"""Compare the same command run uninterrupted over the entire last
grasp and independently restarted at its pre-dwell boundary. Both remain
diagnostic only even when physical and digital checks pass."""
from 进度 import *
def check():
    v='P02';s='land_sweep';t='efficiency'
    part=O/v/'卸载段'/s/'light'
    key='C_L01_239_243'
    b=read(part/'light'/(key+'.json'));a=read(part/t/(key+'.json'))
    assert b['exact']and len(b['comparison'])==6
    d=D/v/'卸载段'/s/'light'/t/key/'记录'
    prev=D/v/'同抓'/s/t/'C_L01_238_243/记录'
    rows=lines(prev/'trace.csv.forces')
    assert rows[0]['index']=='238' and rows[1]['index']=='239'
    n=int(rows[0]['steps']);pairs={}
    x=raw(d/'trace.csv.guard',78);y=raw(prev/'trace.csv.guard',78)
    begin=int(np.searchsorted(y[:,0],x[0,0]));assert begin==n//32
    for k,w,step in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        j=raw(prev/k,w)[n//step:];r=raw(d/k,w)
        pairs[k]=dict(rows=len(r),complete=len(r)==len(j),same=np.array_equal(j.view('u8'),r.view('u8')),sha=sha(d/k),whole=sha(prev/k))
    s4=read(O/v/'同抓'/s/t/'C_L01_238_243.json')
    tail=raw(prev/'thread.f64',18)[-23040:];digit=raw(prev/'2.f64',22)[-23040:]
    end=lines(prev/'trace.csv.departure')[-1]
    assert all(q['same']for q in pairs.values())and a['clear3']and s4['held3']
    assert end['observed']=='CLEAR'and int(end['packets'])==720 and not a['alerts']and not s4['alerts']
    assert len(tail)==23040 and (tail[:,9:11]>0).all()and (tail[:,13]==128.).all()and (tail[:,14]>0.).all()
    assert not digit[:,[4,10,16,9,15,21]].any()
    act=lines(prev/'trace.csv.qualification')[-1];decision=lines(prev/'trace.csv.regrasp')[-1]
    assert int(decision['valid']) and int(decision['release']) and int(decision['views']) and int(act['eligible'])and int(act['above_work'])
    with (prev/'camera/optics.jsonl').open()as f:op=json.loads(f.readline())
    assert op['compatible']and len(op['evidence']['readings'])==2
    ev=read(O/v/'抵肩'/s/(t+'.json'))
    assert ev['hand_free']['active']==ev['hand_free']['n']>=23040
    res=dict(version='S4-C',short_only=True,scored=False,episode_from_tray=False,continuation=a['total'],uninterrupted=s4['steps'],
        protected=False,alarm=s4['alerts'],final_depth_mm=float(tail[-1,16]),hold_steps=len(tail),min_stop_N=float(tail[:,10].min()),
        min_thread_N=float(tail[:,9].min()),min_pairs=int(tail[:,13].min()),release=end,verification=act,camera=op,streams=pairs,
        program=s4['entry']['program'],controller=sha(Path(__file__)),start=238,release_step=243,instant=s4['peak'],window100=s4['mean100'])
    write(O/v/'末抓复证.json',res)
    print('exact',n,len(tail),res['min_stop_N'],res['min_pairs'])
if __name__=='__main__':assert __debug__;check()
