"""Lock additional trajectories at the first action affected by the new
observer. Use these for previously stalled or guarded cases only. The
controller never receives the rule used to select a checkpoint."""
from 同握反证 import *
from 同参核查 import procedure
def select(u,v,t,rule):
    assert rule=='first_probe'
    f=u/v/'新策略/联试整程/整程'/t/'finish'
    tab=lambda n:table(f/('trajectory.csv.'+n))
    probes=tab('reserve');q=tab('regrasp');rows=tab('forces')
    j=next((int(a['turn'])for a in probes if a['active']=='1'),None)
    if not j or not any(int(x['turn'])==j for x in q):return None
    p=next((int(x['index'])for x in rows if float(x['max_stop'])>0 and int(x['index'])>=0),None)
    if not p:return None
    seat=next((int(x['turn'])for x in q if int(x['turn'])<=p<=int(x['open'])),None)
    if not seat or seat<j:return None
    later=[x for x in q if int(x['turn'])>=seat]
    alarm=any(int(a['event'])>0 for a in tab('events'))
    # Include alarms and repeated unsuccessful confirmation on a
    # supported part. No trajectory is selected by its identifier.
    if not(alarm or len(later)>=3 and not any(int(x['release'])for x in later[:3])):return None
    assert not any(int(a['release'])for a in q if int(a['turn'])<j)
    actions=[z for z in rows if int(z['index'])>=0]
    start=sum(int(a['steps'])for a in actions if int(a['index'])<j)
    first=sum(int(a['steps'])for a in actions if int(a['index'])<=j+1)
    hist=[z for z in tab('policy')if z['record']=='turn'and int(z['index'])<j]
    return dict(tag=t,stage=j,open=j+5,offset=start,stable_prefix=first-start,first_supported=seat,
                rev=sum(float(x['command_deg'])<0 for x in hist),active=True,station=sha(f/f'trajectory.csv.at_{j}'),
                selector=sha(Path(__file__)),pressure=float(next(x['min_stop']for x in rows if int(x['index'])==j+5)))
def plan(u,v,name):
    a=read(BASE.parent/v/'统一登记.json');line=[]
    for z in a['cases']:
        p=select(u,v,z['tag'],'first_probe')
        if not p:continue
        j=p['stage'];n=(p['first_supported']-j)//15
        assert j+15*n==p['first_supported']
        # Stop two attempts beyond the old first seating. That horizon
        # may falsify the new response but cannot exhaust the full budget.
        extra=min(n+2,(468-j-5)//15)
        result=procedure(prepare,pick=select)(u,v,name,'first_probe',z['tag'],extra)
        print(result.stem,'start',j,'old seat',p['first_supported'],'extra',extra)
        line.append(result.name)
    return line
if __name__=='__main__':assert __debug__;plan(Path(sys.argv[1]),*sys.argv[2:4])
