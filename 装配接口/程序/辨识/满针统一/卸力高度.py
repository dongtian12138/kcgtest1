"""Screen motion at the cuff over 240 Hz packets, for offline diagnosis.
This is not a native clearance certificate. Use full-state checks separately.
"""
from 法兰间距 import *
def phase(v,t,s,save=True):
    p,m,o=paths(v,t);doc=O/v/(s+'.json');r=read(doc)
    d=D/v/s/'记录'
    model=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));x=mj.MjData(model);load(model,x,p)
    w=get(v,d/'trace.csv.guard',78);q=get(v,d/'trace.csv.sensing',14);u=get(v,d/'trace.csv.poses',31)
    start=int(w[0,0]-round(w[0,3]*7680))
    I=w[:,0].astype(int)-start-1
    assert I[0]>=0 and I[-1]<len(u)
    A,_,_=distance(model,x,u[I,1:])
    rows=[]
    for j in np.unique(q[:,1]).astype(int):
        if j<205 or j>226:continue
        active=np.flatnonzero(w[:,1]==j)
        for y in range(0,len(active),120):
            k=active[y:y+120]
            row=dict(index=int(j),mode=int(w[k[0],2]),t=q[k[0],0],relative=y/240,measured=q[k,4].min(),setpoint=q[k,9].min(),minima=A[k,:,0].min(0).tolist())
            rows.append(row)
            if min(row['minima'])<.75:
                print(j,y/240,round(row['measured'],3),round(row['setpoint'],3),np.round(row['minima'],3),flush=True)
    if save:write(O/v/'松力轨迹'/('-'.join(s.split('/'))+'_压力阶段.json'),dict(reader=sha(Path(__file__)),evidence=sha(doc),rows=rows))
if __name__=='__main__':assert __debug__;phase(*sys.argv[1:])
