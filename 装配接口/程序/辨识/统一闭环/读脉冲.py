"""Post hoc analysis of the previous assertion and motion until unloading.
Any proposed measurement uses only received packets. Ground truth follows."""
from 支点 import *
from 指令与驱动 import raw
import numpy as np,math
def explore(p):
    f=p/'finish';g=raw(f/'trajectory.csv.sensing',14);gu=raw(f/'trajectory.csv.guard',78)
    d=raw(p/'2.f64',22);z=raw(f/'m2_steps.f64',18)
    event=table(f/'trajectory.csv.forces');ref=table(f/'trajectory.csv.lock')
    print(p.name)
    print('  i | ta tb tc tm tp | mv mp m7br  net  | arm adv | body0 min_stop | taps')
    for a in table(f/'trajectory.csv.reserve'):
        if a['active']!='1':continue
        j=int(a['turn']);r=next(x for x in ref if int(x['index'])==j)
        origin=np.array([float(r['open_N']),float(r['open_Nm'])])
        def read(i):
            s=g[g[:,1]==i].copy();s[:,2:4]-=origin
            return s
        w=read(j);x=read(j+2)[:600];i0=int(w[0,0])-1;i=int(x[0,0])-1;k=int(x[-1,0])
        def peak(tm,L=24):
            a=np.cumsum(np.r_[0.,tm])
            return max((a[L:]-a[:-L])/L)
        def active(q):return q[q[:,3]>.55]
        a,b=w[:,3],x[:,3]
        sum_m=active(x)
        y0=float(z[i0,16]);y1=float(z[k-1,16]);stop=float(z[k-1,10]);st=float(z[i-1,10])
        print('%3d'%j, *('%.3f'%v for v in [peak(a),peak(a,12),peak(a,6),max(a),peak(b),peak(b,12),peak(b,6),max(b),b[-24:].mean(),-np.diff(x[:,5])@(.5*(b[1:]+b[:-1]))]),'|',*(round(v,3) for v in [w[0,5]-w[-1,5],w[0,4]-x[-1,4]]),'|',round(y0,4),round(y1,4),round(st),round(stop))
if __name__=='__main__':
    for p in sorted((Path(sys.argv[1])/'统一闭环/来源').glob('A_L??')):explore(p)
