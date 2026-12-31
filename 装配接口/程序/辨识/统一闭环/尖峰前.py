from 支点 import *
from 指令与驱动 import raw
import numpy as np,sys
def see(d,tag,j):
    a=d/tag;guard=raw(a/'finish/trajectory.csv.guard',78)
    f=raw(a/'finish/trajectory.csv.sensing',14)
    block=guard[guard[:,1]==j];q=f[f[:,1]==j];meter=raw(a/'2.f64',22)
    begin=sum(int(x['steps'])for x in table(a/'finish/trajectory.csv.forces')if 0<=int(x['index'])<j)
    n=next(int(x['steps'])for x in table(a/'finish/trajectory.csv.forces')if int(x['index'])==j)
    idx=int(np.argmax(meter[begin:begin+n][:,[7,13,19]].max(1)))+begin
    print(tag,j,'peak',idx-begin,'of',n,'hand=',np.round(meter[idx,[19,13,7]],3),'τ=',round(meter[idx,[20,14,8]].sum()*.001,3))
    print('time_ms wrist_F,M,φ,z rate angleReq F2=normal,side,axial,est,risk,Bridge,cmd-Hall  true')
    k=np.searchsorted(q[:,0],idx+1)
    for i in [k-96,k-60,k-36,k-24,k-12,k-6,k-3,k-1,k+4]:
        if i<1 or i>=len(block):continue
        t=block[i];r=q[i]
        print(round((r[0]-idx)/7.68),*[round(u,3)for u in (r[2],r[3],q[0,5]-r[5],q[0,4]-r[4],240*(q[i-1,10]-r[10]),q[0,10]-r[10],t[44],t[47],t[50],t[53],t[59],t[14],t[20]-t[11],meter[int(r[0])-1,13])])
if __name__=='__main__':
 for k in sys.argv[2:]:
    t,j=map(int,k.split('.'));see(Path(sys.argv[1])/'统一闭环/来源','A_L%02d'%t,j)
