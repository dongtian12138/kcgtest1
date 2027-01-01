"""One strip for 3D, supported fraction weighted across 36 strips for centered motion."""
from 材料参数 import *
from 屏蔽簧力表 import coverage,save
from 移动检具 import Tab
import time
def interference(D,off=0.,crest=9.45):
    p=profile(crest)
    a=np.argmax(p[:,1])
    free=np.interp(D-S['entry_chamfer'],p[:a+1,0],p[:a+1,1],left=0.)
    return np.maximum(0.,free-S['Rsocket']+off)
def centered(tab,D,off=0.):
    n=coverage().sum()
    a=tab.series(D,off)
    # Central secant of the equilibrated potential removes the one-sided
    # ambiguity at CAD corners, with exact trapezoidal integrated work.
    fz=np.gradient(a[:,3],D)*n
    fr=a[:,0]*n
    fz[fr==0]=0.
    assert np.min(fz)>-1e-6 and np.min(fr)>=0
    fz[fz<0.]=0.
    return np.c_[D,interference(D,off,tab.crest),fr,fz],a
if __name__=='__main__':
    D=np.linspace(7.75,12.75,1001)
    tab=Tab()
    q,a=centered(tab,D)
    save(result/'shield_moving_uncoupled.csv',q)
    print('centered',q[-1],q[np.argmin(abs(D-10.22))])
