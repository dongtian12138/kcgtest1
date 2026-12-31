"""Independent audit of bench-triggered and sensor-triggered turns.
No resumed state or true geometry may enter a control decision."""
from 进度 import *
from 复核 import independent
def audit(v,parent,name,previous=None,t='C_L01'):
    q,=(O/v/'同抓'/parent/name).glob(t+'_*.json');a=read(q)
    assert not a['scored']
    p=D/q.relative_to(O).with_suffix('')/'记录';assert a['receipt']==sha(p/'receipt.json')
    h=raw(p/'thread.f64',18);f=raw(p/'2.f64',22);r=raw(p/'trace.csv.guard',78);s=raw(p/'trace.csv.sensing',14);m=raw(p/'trace.csv.ticks',29)
    assert h.shape[0]==f.shape[0]==a['steps'] and len(r)==len(m)==len(s)
    assert np.array_equal(r[:,:2],s[:,:2])and np.all(np.diff(s[:,0])==32)
    start=int(s[0,0]-32);assert abs(r[0,3]*7680-32)<1.e-6
    assert np.allclose(s[:,3],m[:,19]*.001,atol=1e-12,rtol=0)
    # Slices must not re-estimate the transducer's bias by assuming
    # their first measured sector was unloaded. Recover it from the
    # entire original zero acquisition and cross-check filter dynamics.
    ticks=raw(paths(v,t)[0]/'finish/trajectory.csv.ticks',29)
    z=s[1:,3]+10.8*np.diff(s[:,3])
    bias=m[1:,13]*.001-z
    assert np.ptp(bias)<1e-11
    first=ticks[59:179,13].mean()*.001
    assert abs(first-bias[0])<1e-10,(first,bias[0])
    proof=D/v/'检具标尺';refdoc=proof/'标尺.json'
    if not refdoc.exists():write(refdoc,dict(reference_Nm=ref(),bench=sha(S4/'验证/汇总/C_检查.json')))
    assert read(refdoc)['reference_Nm']==ref()
    readback=independent(proof,None)(p,p/'receipt.json','trace.csv')
    lock=lines(p/'trace.csv.lock')[0]
    sm=float(lock['sigma_Nm']);zero=float(lock['open_Nm'])
    signal=m[:,13]*.001-first-zero
    mean=np.convolve(signal,np.ones(6)/6.,mode='valid')
    limit=1.50+3.*math.sqrt(2.)*sm
    hit=np.flatnonzero((mean>limit)&(r[5:,2]==6))
    idx=np.flatnonzero(h[:,10]>0)
    target=len(f)if not len(idx)else int(idx[0])
    def at(i):
        if 0<=i<len(h):return dict(step=i,depth_mm=float(h[i,16]),seat_N=float(h[i,10]),pairs=int(h[i,13]),time_s=i/7680)
    def extrema(i):
        y=h[i:];off=f[i:]
        if len(y)==0:return None
        return dict(n=len(y),time_s=len(y)/7680,shoulder_N=float(y[:,10].min()),work_face_N=float(y[:,9].min()),
            seal_N=float(y[:,14].min()),pairs=int(y[:,13].min()),active=int((y[:,10]>0.).sum()),hand_steps=int(np.any(off[:,[4,10,16,9,15,21]]!=0,axis=1).sum()))
    last_hand=int(np.flatnonzero(np.any(f[:,[4,10,16,9,15,21]]!=0,axis=1))[-1])
    pairs={}
    if previous:
        old=D/v/'同抓'/parent/previous/q.stem/'记录'
        for fn,w,shift in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.poses',31,1),('trace.csv.sensing',14,32),('trace.csv.guard',78,32)]:
            b=raw(old/fn,w);x=raw(p/fn,w);n=min(len(b),len(x))
            assert n>0
            firstdiff=np.flatnonzero(np.any(x[:n].view('u8')!=b[:n].view('u8'),axis=1))
            pairs[fn]=dict(prefix=int(firstdiff[0])if len(firstdiff)else n,first_sha=sha(old/fn),second_sha=sha(p/fn),stride=shift)
    doc=dict(branch=name,parent=parent,evidence=sha(q),script=sha(Path(__file__)),scored=False,reference=ref(),test_signal=readback,
           counter=previous,matched=pairs,hz=7680,rows=len(f),tare_Nm=first,short_window_limit_Nm=limit,
           short_window_first=at(int((hit[0]+6)*32-1))if len(hit)else None,first_shoulder=at(target),after_first=extrema(target),
           end=at(len(f)-1),hand_free=extrema(last_hand+1),last_contact_step=last_hand,max_shoulder_N=float(h[:,10].max()),
           drive_pre=f[:target,[19,13,7]].max(0).tolist(),drive_post=f[target:,[19,13,7]].max(0).tolist()if target<len(f)else None,
           full_peak=a['peak'],averaged_peak=a['mean100'],drive=lines(p/'trace.csv.qualification'),release=lines(p/'trace.csv.regrasp'),
           transfer=lines(p/'trace.csv.transfer_state'),alerts=lines(p/'trace.csv.events'))
    write(O/v/'抵肩'/parent/(name+'.json'),doc)
    print(name,'observed',doc['first_shoulder'],'end',doc['end']['depth_mm'],'unguarded',not doc['alerts'],'off',doc['hand_free'])
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
