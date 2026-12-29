"""Depth sensitivity of the two directions. The presented photo pose is
an estimate and the three backlash values are deterministic test inputs.
"""
from 逐步手感 import *
import itertools,json
def case(build,depth,backlash,play,hz,damping):
    rows=[]
    for sign in (1,-1):
        tag={}
        r=experiment_side(sign,hz,version=build,D=depth,flank=backlash,play=play,register=tag,damping=damping,dump=hz==1024000 and build!="B")
        rows.append(r|tag)
    return rows
if __name__=='__main__':
    rows=[]
    for d,b,x,k in itertools.product([11.5,12.35,13.32,13.62,13.92],[.1,.5,.9],[0.,.5,1.],'ABC'):
        rows+=case(k,d,b,x,128000,30.)
    for k,c in itertools.product('ABC',[10.,30.]):
        rows+=case(k,13.62,.5,0.,1024000,c)
    csvfile(out/'插深起点.csv',rows)
    summary=[]
    for v,d0 in itertools.product('ABC',[11.5,12.35,13.32,13.62,13.92]):
        z=[a for a in rows if a['version']==v and a['start_mm']==d0 and a['hz']==128000]
        assert len(z)==18
        groups=list(zip(z[::2],z[1::2]))
        summary.append(dict(build=v,start_mm=d0,matched=len(groups),
            more_loose=sum(y['slow_fraction_5']>x['slow_fraction_5'] for x,y in groups),
            only_loose=sum(x['over_10ms_5']==0 and y['over_10ms_5']>0 for x,y in groups),
            min_forward_rad_s=min(x['min_speed_rad_s']for x,y in groups),max_seat_N=max(x['peak_seat_N']for x in z)))
    csvfile(out/'插深统计.csv',summary)
