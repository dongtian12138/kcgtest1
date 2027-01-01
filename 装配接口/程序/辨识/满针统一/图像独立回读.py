"""Evaluate already-acquired mounted camera images. All truth comparison is done afterwards."""
from 进度 import *
from 外环角观测 import infer,period
import time
def img(fn,p):
    with np.load(fn)as z:return tuple(z[p+'_'+k]for k in ('z','rays','matrix'))
def load(v):
    sys.path[:0]=[str(cmodel(v))]
    from twin.arm import H_B,B_W
    from twin.route import CENTER
    from twin.estimate import fit_rim
    from twin import rays
    return CENTER,fit_rim,H_B@B_W,rays.usd('nut')
if __name__=='__main__':
    v='P56';p=paths(v,'C_L01')[0]
    target=D/v/'抵肩窗口/near/monotone_stop_direct_198/记录/camera/exposure_198.npz'
    a=img(p/'pickup/depth.npz','fixture')
    b={k:img(target,k)for k in ['wrist','fixed']}
    args=load(v)
    t=time.perf_counter()
    print(infer(a,b,*args));print('s',time.perf_counter()-t)
