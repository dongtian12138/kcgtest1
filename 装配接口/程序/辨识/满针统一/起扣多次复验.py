"""Compare actual overlapping samples of independent bounded probes.
The final marker is not an assembly grade or an independent tray run.
Keep collar motion during the open hand separate from driven motion."""
from 进度 import *
from 接触扇区 import get
from scipy.spatial.transform import Rotation
def inspect():
    v='P73';t='C_L15'
    p,g,o=paths(v,t)
    socket=np.asarray(read(p/'pickup/parameters.json')['socket'])[:3,:3]
    a=D/v/'试段/guided_feed/C_L15_13_43';b=D/v/'同抓/guided_feed/rising_feed/C_L15_43_63'
    earlier=read(O/v/'前次换抓前后.json')
    old=read((O/a.relative_to(D)).with_suffix('.json'))
    alt=read((O/b.relative_to(D)).with_suffix('.json'))
    assert not alt['scored']and not old['score'] and earlier['identical_prefix']
    start=read(b/'登记.json');q=old['plan']
    assert start==alt['entry']and start['locked']==sha(a/'登记.json')
    assert start['signals']['finish/trajectory.csv.at_43']==sha(a/'记录/trace.csv.at_43')
    assert sha(b/'记录/receipt.json')==alt['receipt'] and sha(b/'登记.json')==read(b/'记录/receipt.json')['registration']
    assert start['program']['program']==earlier['sequence'][0]['program']
    assert q['program']['program']==earlier['sequence'][-1]['program']
    actions=lines(a/'记录/trace.csv.forces');window=lines(b/'记录/trace.csv.forces')
    seen=sum(int(z['steps'])for z in actions if int(z['index'])<43)
    span=int(actions[-1]['steps'])
    assert seen==start['at']and actions[-1]==window[0] and span==alt['prefix']
    basis=read(O/v/'初握核对/guided_feed-C_L15_13_43.json')
    result={}
    for src,w,scale in [('2.f64',22,1),('thread.f64',18,1),('trace.csv.guard',78,32),
             ('trace.csv.sensing',14,32),('trace.csv.poses',31,1),('trace.csv.mesh',4,1)]:
        x=get(v,a/'记录'/src,w);y=get(v,b/'记录'/src,w)
        assert hashlib.sha256(x).hexdigest()==basis['prefix'][src]['sha']==old['streams'][src]['sha']
        cut=seen if scale==1 else int(np.searchsorted(x[:,0],y[0,0]))
        assert np.array_equal(x[cut:].view('u8'),y[:len(x)-cut].view('u8')) and cut<len(x)
        result[src]=dict(shared_rows=len(x)-cut,sha=hashlib.sha256(y).hexdigest())
    details=[]
    for d,rows in [(a,actions),(b,window)]:
        z=get(v,d/'记录/trace.csv.poses',31);f=get(v,d/'记录/2.f64',22);h=get(v,d/'记录/thread.f64',18)
        assert len(z)==len(f)==len(h)==sum(int(r['steps'])for r in rows)
        n=0
        for r in rows:
            i=n;n+=int(r['steps'])
            if d==b and int(r['index'])==43:continue
            normal=socket.T@Rotation.from_quat(np.roll(z[n-1,25:29],-1)).as_matrix()[:,2]
            roll=np.degrees(float(r['spin1'])-float(r['spin0']))
            clear=not f[i:n,[7,13,19]].any()
            delta=float(r['depth1'])-float(r['depth0'])
            details.append(dict(op=int(r['index']),steps=n-i,angle=roll,drive=int(r['act'])==6,
                depth=h[n-1,16],body_delta_mm=delta,play=z[n-1,29],thread=h[n-1,9],
                stop=h[n-1,10],tilt=np.degrees(np.arctan2(np.linalg.norm(normal[:2]),normal[2])),
                flange_N=float(f[i:n,[9,15,21]].max()),fingers=f[i:n,[19,13,7]].max(0).tolist(),free=clear))
    note=dict(formal=False,score=False,versions=2,steps_without_overlap=old['count']+alt['steps']-span,
              overlap=result,entry=sha(O/v/'前次换抓前后.json'),prior=sha(a/'登记.json'),current=sha(b/'登记.json'),
              script=sha(Path(__file__)),earlier_alarms=old['alerts'],final_alarms=alt['alerts'],data=details)
    write(O/v/'四次初握.json',note)
    for r in details:
        if r['drive']or r['op']in [18,33,48,63]:
            print(r['op'],np.round([r['angle'],r['depth'],r['body_delta_mm'],r['tilt'],r['thread'],max(r['fingers'])],4))
if __name__=='__main__': assert __debug__;inspect()
