"""Earlier predictive challenge for every previously guarded or repeatedly
stalled trajectory. Start just before the first main stroke with the common
upper grip. There is no per-case choice of a gain, angle, or starting outcome."""
from 支点 import *
from 同参核查 import procedure
from 名义可用传矩 import policy,nominal
from 指令与驱动 import raw
from 同握验算 import digest
from 保护回读 import sample
from 受力全窗 import worst,COLS
from 末段判读 import receipt
from 正转短段 import measure
import 同握反证 as origin,首个复探
import numpy as np

def marker(u,v,t,rule):
    p=首个复探.select(u,v,t,'first_probe')
    if not p:return None
    src=u/v/'新策略/联试整程/整程'/t/'finish'
    log=lambda n:table(src/('trajectory.csv.'+n))
    j=int(log('shoulder')[0]['measure'])+3
    assert j<=p['stage']and rule=='initial_shoulder'
    rows=[x for x in log('forces')if int(x['index'])>=0]
    past=[x for x in log('policy')if x['record']=='turn'and int(x['index'])<j]
    first=sum(int(x['steps'])for x in rows if int(x['index'])<j)
    return dict(tag=t,first_supported=p['first_supported'],first_probe=p['stage'],stage=j,open=j+5,offset=first,
           rev=sum(float(x['command_deg'])<0 for x in past),station=sha(src/f'trajectory.csv.at_{j}'),
           rule=sha(Path(__file__)))
def plan(u,v,method):
    src=read(BASE.parent/v/'统一登记.json')
    builder=procedure(origin.prepare,policy=policy,pick=marker)
    for item in src['cases']:
        t=item['tag'];label='initial_shoulder';q=marker(u,v,t,label)
        if not q:continue
        j=q['stage'];n=(q['first_supported']-j)//15
        assert n>=0 and j+15*n==q['first_supported']
        k=min(n+2,(468-j-5)//15)
        f=builder(u,v,method,label,t,k)
        print(f.stem,j,n,k)
def inspect(u,v,method,ident):
    base=OUT/'同握反证'/v/method;f=base/(ident+'_登记.json');r=read(f)
    selection=r['selection'];t=selection['tag'];j=selection['stage']
    area=origin.root(u,v)/method/ident/'记录'
    assert read(area/'receipt.json')['source']==r['source']
    assert not read(area/'run.json')['warnings']
    u0=u/v/'新策略/联试整程/整程'/t
    reference=read(u0/'manifest.json')
    assert reference[f'finish/trajectory.csv.at_{j}']==selection['station']
    f0=u/v/'冷存'/t/'索引.json'
    q=raw(area/'trace.csv.guard',78);n=len(q)
    original=sample(u0/'finish/trajectory.csv.guard',f0,'主试/finish/trajectory.csv.guard',78)
    start=int(np.searchsorted(original[:,0],q[0,0]));captured=original[start:start+n]
    assert q[0,1]==captured[0,1]==j
    # The rate update must be causal. Until a measured positive finger
    # request is actually rescaled the samples and plant must coincide.
    common=min(len(captured),n)
    delta=(q[:common,64:67]!=captured[:common,64:67]).any(axis=1)
    change=np.flatnonzero(delta);k=int(change[0])if len(change)else common
    assert k>0 and np.array_equal(q[:k],captured[:k])
    if k<common:
        assert np.array_equal(q[k,:43],captured[k,:43])
        assert np.all(q[k,64:67]<=captured[k,64:67])
        assert np.any(q[k,64:67]<captured[k,64:67])
    matched=digest(captured[:k])
    del captured,original
    base_force=sample(u0.with_name(t+'-meter')/'2.f64',f0,'监测/2.f64',22)
    idx=selection['offset']
    x=raw(area/'2.f64',22);thread=raw(area/'thread.f64',18)
    assert len(x)==len(thread)
    assert abs(x[0,0]-base_force[idx,0])<1.e-7
    size=k*32-32
    assert size>0 and np.array_equal(x[:size],base_force[idx:idx+size])
    readrows=lambda name:table(area/('trace.csv.'+name))
    led={n:readrows(n)for n in ('qualification','regrasp','gap','events','reserve','preload','forces')}
    from 单次做功 import observer
    calculate=observer()if method=='stroke'else measure
    proof=calculate(area,area/'receipt.json')
    status=receipt(led,proof)
    result=led['forces'][-1];issued=status['permitted']
    assert not any(a['actual_permit'] and (a['stop_N']<=0 or a['thread_N']<=0 or a['hand_steps'])for a in proof['data'])
    active=[]
    for info in proof['data']:
        turn=info['turn'];op=info['opening'];w=q[(q[:,1]==turn)|(q[:,1]==turn+1)][-24:]
        bound=float(next(z for z in led['preload']if int(z['index'])==op)['bridge_band_Nm'])
        avg=w[:,16:19].mean(0)
        equal=max(0.,(min(avg)-bound)/.120*3*.45*.0236);pool=nominal(avg,bound)
        label=float(next(z for z in led['qualification']if int(z['turn'])==turn)['balanced_capacity'])
        exp=pool if method in ('poolrate','proportional','pooled','stroke')else equal
        assert len(w)==24 and abs(label-exp)<1.e-8
        active.append(dict(turn=turn,indicator_Nm=label,equal_Nm=equal,allocatable_Nm=pool))
    held=bool(issued and result['index']=='-1'and int(result['steps'])==23040 and
           (thread[-23040:,10]>0).all()and (thread[-23040:,9]>0).all() and not x[-23040:,[4,10,16,9,15,21]].any()
           and not x[:,[21,15,9]].any()and not (area/'cable_hand.f64').stat().st_size)
    data=x[:,COLS]
    z=dict(source=sha(f),driver=sha(Path(__file__)),same_guard=matched,input_packets=k,first_step=int(q[0,0]),
         verified_force_prefix=size,initial=selection,history=digest(x[:size]),full_steps=len(x),scored=False,
         streams={a:sha(area/a)for a in ['2.f64','thread.f64','trace.csv.guard','trace.csv.sensing','trace.csv.forces','trace.csv.regrasp']},
         start_turn=j,probes=proof,opening=issued,hold3=held,measured=active,alarm=led['events'],
         high_N=data.max(0).tolist(),mean100_N=[worst(y,100)[0]for y in data.T],
         above_s=float((data.max(1)>30).sum()/7680.),depth=float(thread[-1,16]),stop_N=float(thread[-1,10]))
    write(base/(ident+'.json'),z)
    print(ident,k,size,issued,'local 3s',held,'peak',np.round(z['high_N'],2),'mean',np.round(z['mean100_N'],2),len(z['alarm']))
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve()
    {'select':plan,'run':origin.launch,'read':inspect}[sys.argv[2]](u,*sys.argv[3:])
