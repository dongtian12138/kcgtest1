"""Choose at the first upper-grip turn for additional diagnostic
validation. Unlike the whole course, this has no formal success count."""
from 支点 import *
import 肩部联试 as early
from 同参核查 import procedure
import 同握反证 as station
def select(u,v,t,rule):
    assert rule=='first_probe'
    f=u/v/'新策略/联试整程/整程'/t/'finish'
    stages=table(f/'trajectory.csv.forces')
    first=int(next(r['turn']for r in table(f/'trajectory.csv.reserve')if r['active']=='1'))
    contact=next(int(r['index'])for r in stages if float(r['max_stop'])>0. and int(r['index'])>=0)
    seat=max(int(k['index'])for k in stages if k['act']=='6'and int(k['index'])<=contact)
    return dict(stage=first,first_supported=seat)
def register(u,v,method):
    import types
    pre=types.SimpleNamespace(select=select)
    marker=procedure(early.marker,首个复探=pre)
    create=procedure(station.prepare,policy=early.policy,pick=marker)
    for r in read(BASE.parent/v/'统一登记.json')['cases']:
        t=r['tag'];q=marker(u,v,t,'initial_shoulder')
        j=q['stage'];n=(q['first_supported']-j)//15
        assert n>=0 and q['first_supported']==j+15*n
        f=create(u,v,method,'initial_shoulder',t,min(n+2,(468-j-5)//15))
        print(f.stem)
if __name__=='__main__':
    assert __debug__;register(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
