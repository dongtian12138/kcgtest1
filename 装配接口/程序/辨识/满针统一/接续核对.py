"""Byte-comparison from one S5 physical checkpoint to the next.
Do not use unseen checkpoint state to produce the trajectory."""
from 公用 import *
from 试段 import points
import mujoco as mj,numpy as np,struct
def measure(v,t,j,k):
    assert fifth(v)and k>j and spec(v)['physical_history']==1016
    src=paths(v,t)[0];job,d,sealed=points(v,t,j,k,'exact');q=read(sealed)
    assert not q['score']and q['plan']['inputs']['finish/trajectory.csv.at_'+str(j)]==sha(src/'finish'/('trajectory.csv.at_'+str(j)))
    assert all(w['common']==w['rows']and w['rows']>0 for w in q['streams'].values())
    m=mj.MjModel.from_binary_path(str(src/'start/live.mjb'));assert m.nuserdata==1016
    st=mj.mjtState.mjSTATE_INTEGRATION
    n=mj.mj_stateSize(m,st);score={}
    def state(f):
        with f.open('rb')as fd:
            magic,idx,hz,count=struct.unpack('<iiii',fd.read(16))
            assert (magic,idx,hz,count)==(0x4c425236,k,7680,n)
            a=np.frombuffer(fd.read(n*8),'<f8').copy()
        assert len(a)==n
        data=mj.MjData(m);mj.mj_setState(m,data,a,st)
        return a,data.userdata.copy()
    u=src/'finish'/('trajectory.csv.at_'+str(k));w=d/('trace.csv.at_'+str(k))
    x,a=state(u);y,b=state(w)
    assert np.array_equal(x.view('u8'),y.view('u8'))and np.array_equal(a.view('u8'),b.view('u8'))
    summary=[]
    for label,first,last in [('thrust',0,12),('lip',12,140),('tangent',140,1016)]:
        summary.append(dict(range=[first,last],signal=label,nonzero=int(np.count_nonzero(a[first:last]))))
    doc=dict(shape=m.nuserdata,hash=hashlib.sha256(a.tobytes()).hexdigest(),history=summary,full_state=n,
             all_state_equal=True,first=j,next=k,actual=sha(u),rebuilt=sha(w),records=q['streams'],evidence=sha(sealed),
             compiler=sha(cmodel(v)/'finish/station.hpp'),program=sha(Path(__file__)),scored=False)
    print(j,k,q['count'],n,summary)
    write(O/v/'接续'/(t+'_'+str(j)+'_'+str(k)+'.json'),doc)
if __name__=='__main__':assert __debug__;measure(*sys.argv[1:3],*map(int,sys.argv[3:5]))
