"""Measure actual transfer and candidate observables on terminal slices."""
from 支点 import *
from 指令与驱动 import raw
import numpy as np,math
def extract(U,f):
    d=read(f);s=d['stamp'];t=s['tag'];p=U/'统一闭环/实验'/f.parent.name/f.stem/'记录'
    g=raw(p/'trace.csv.sensing',14);z=raw(p/'thread.f64',18);hand=raw(p/'2.f64',22)
    forces=table(p/'trace.csv.forces');bounds={};idx=0
    for r in forces:
        if int(r['index'])<0:continue
        n=int(r['steps']);bounds[int(r['index'])]=(idx,idx+n);idx+=n
    for u in d['signals']['reserve']:
        i=int(u['turn']);h=next(a for a in d['signals']['lock'] if int(a['index'])==i);f0=float(h['open_N']);m0=float(h['open_Nm'])
        if u['active']=='0':continue
        a,b=bounds[i];c,e=bounds[i+2];force=hand[a:e][:,[19,13,7]]
        p0=g[g[:,1]==i,:];p1=g[g[:,1]==i+2,:][:600]
        def block(p):
            T=p[:,3]-m0;F=p[:,2]-f0;phi=p[0,5]-p[:,5]
            def peak(v,w):
                c=np.cumsum(np.r_[0.,v]);return np.max((c[w:]-c[:-w])/w)
            return [*map(float,(T.max(),peak(T,24),T[-24:].mean(),peak(T+.004*F,24),peak(T+.004*F,6),np.max(T+.004*F),phi.max(),phi[-1]))]
        final=[x for x in d['signals']['regrasp']if int(x['turn'])==i]
        marks=''.join(k for b0,k in [('valid','v'),('balanced','b'),('original','O'),('work','W'),('release','YES')]if final[0][b0]=='1')if final else '·'
        load=float(z[e-1,10]);p0,p1=map(block,(p0,p1))
        print(f.parent.name,t,i,round(z[a,16],4),round(z[e-1,16],5),round(load,1),'|',*(round(a,3)for a in p0[:5]),'|',*(round(a,3)for a in p1[:5]),'|',round(float(u['net_work_J'])*1000,1),round(force.max(),1),marks)
if __name__=='__main__':
 U=Path(sys.argv[1])
 for k in sys.argv[2:]:
    for f in sorted((OUT/'短段'/k).glob('*.json')):extract(U,f)
