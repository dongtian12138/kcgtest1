from 支点 import *
from 指令与驱动 import raw
import numpy as np
def status(U,names):
    runs=[U/'统一闭环/实验'/name for name in names]
    for src in runs:
        for f in sorted(src.glob('A_L*/记录')):
            if not(f/'2.f64').exists():continue
            z=raw(f/'thread.f64',18);f1=raw(f/'2.f64',22);p=raw(f/'trace.csv.sensing',14)
            m=min(len(z),len(f1));pulses=table(f/'trace.csv.reserve');steps=table(f/'trace.csv.forces')
            records=table(f/'trace.csv.regrasp');flags=table(f/'trace.csv.events')
            if not m:continue
            info=[];marks=table(f/'trace.csv.lock')
            if len(p):
                for k in ([int(c['index']) for c in marks][-1:] or [int(p[-1,1])]):
                    ref=next((row for row in marks if int(row['index'])==k),None)
                    off=float(ref['open_Nm'])if ref else .0
                    for j in [k,k+2]:
                        w=p[p[:,1]==j][:600 if j==k+2 else None]
                        if len(w)<12:continue
                        t=w[:,3]-off;s=np.cumsum(np.r_[0.,t]);peak=max((s[12:]-s[:-12])/12)
                        area=np.deg2rad(-np.diff(w[:,5]))@(.5*(t[:-1]+t[1:]))
                        info.append(f'{j}:M{peak:.3f}/E{1e3*area:.1f}')
            print(src.name,f.parent.name,'done'if (f/'run.json').exists()else 'running',m,'act',int(p[-1,1])if len(p)else None,'D',round(z[m-1,16],5),'stop',round(z[m-1,10],2),'peak',round(f1[:m][:,[7,13,19]].max(),2),' '.join(info),
                ''.join('Y'if v['release']=='1'else 'V'if v['views']=='0'else 'T'if v['original']=='1'else 'w'if v['work']=='1'else '-'for v in records),[v['event']for v in flags])
if __name__=='__main__':status(Path(sys.argv[1]),sys.argv[2:])
