"""Run isolated action comparisons from the same recorded state. A pure
capacity observer comparison must preserve motion through the probe.
An actuator comparison must preserve the preceding inputs and may only
reduce the initial positive finger command."""
from 支点 import *
from 名义可用传矩 import policy,nominal
from 同参核查 import procedure
from 受力全窗 import worst,raw,COLS
from 正转短段 import measure
from 末段判读 import receipt
from 同握验算 import digest
import 加力对照 as source,短段,末段预选,正转短段,同批检查
import numpy as np

def affected(u,group,key):
    d=source.signals(u,group,key)
    result=source.events(u,group,key)
    for z in table(d/'trace.csv.qualification'):
        if all(z[h]=='1'for h in ('condition','above_work','beyond_detent'))and z['eligible']=='0':
            result.append(int(z['turn']))
    return sorted(set(result))
prepare=procedure(source.prepare,policy=policy,events=affected)
launch=procedure(source.launch,prepare=prepare)
def review(u,group,key,j,name):
    job,src,target,m,plan=prepare(u,group,key,j,name)
    d=target/'记录';old=source.signals(u,group,key)
    q=raw(old/'trace.csv.guard',78);z=raw(d/'trace.csv.guard',78)
    idx=int(np.searchsorted(q[:,0],z[0,0]));q=q[idx:idx+len(z)]
    ours=raw(d/'2.f64',22);base=raw(old/'2.f64',22)[job['start']:job['start']+len(ours)]
    assert abs(ours[0,0]-base[0,0])<1.e-9
    def same(a,b):
        n=min(len(a),len(b));f=np.flatnonzero((a[:n].view('u8')!=b[:n].view('u8')).any(axis=1))
        return int(f[0])if len(f)else n
    k=same(q[:,64:67],z[:,64:67]);prefix=same(base,ours)
    assert k>0 and prefix>=k*32-32
    if name=='pooled':
        assert k>=np.sum(z[:,1]<=j+2)
    elif k<min(len(q),len(z)):
        assert np.array_equal(q[k,:43],z[k,:43])
        assert np.all(z[k,64:67]<=q[k,64:67])
        assert np.any(z[k,64:67]<q[k,64:67])
    phases=table(d/'trace.csv.forces')
    stats={n:table(d/('trace.csv.'+n))for n in ('regrasp','reserve','preload','qualification','gap','events')}
    evidence=measure(d,d/'receipt.json');actual=receipt(stats,evidence)
    report=stats['qualification'][0];a0=report['turn']
    assert j==int(a0)
    bridge=z[(z[:,1]==j)|(z[:,1]==j+1)][-24:,16:19]
    measured=bridge.mean(0);band=float(stats['preload'][0]['bridge_band_Nm'])
    equal=3*.45*.0236/.120*max(0.,float(measured.min())-band)
    pool=nominal(measured,band)
    if not stats['events']:
        estimate=pool if name in ('poolrate','pooled','proportional','stroke')else equal
        assert abs(estimate-float(report['balanced_capacity']))<1.e-8
    y=raw(d/'thread.f64',18)
    assert len(y)==len(ours)
    ready=bool(actual['permitted']and phases[-1]['index']=='-1'and int(phases[-1]['steps'])==23040 and
          np.all(y[-23040:,10]>0.)and np.all(y[-23040:,9]>0.)and not ours[-23040:,[4,10,16,9,15,21]].any()
          and not (d/'cable_hand.f64').stat().st_size)
    def peaks(a):
        return dict(peak_N=a.max(0).tolist(),peak100_N=[worst(p,100)[0]for p in a.T],
          over30_ms=float((a.max(1)>30.).sum()/7.68))
    n0=sum(int(s['steps'])for s in table(old/'trace.csv.forces')if j<=int(s['index'])<=j+5)
    n1=sum(int(s['steps'])for s in phases if j<=int(s['index'])<=j+5)
    orig=raw(old/'2.f64',22)[job['start']:job['start']+n0]
    doc=dict(name=name,registration=sha(plan),software=sha(Path(__file__)),motion=sha(m/'finish/continuous.cpp'),
        initial_sensor_blocks=k,physical_prefix=prefix,matched=digest(ours[:prefix]),primary=False,actual=peaks(ours[:n1,COLS]),
        before=peaks(orig[:,COLS]),events=stats['events'],nominal_Nm=pool,equal_Nm=equal,probe=evidence,
        permission=actual['permitted'],three_seconds=ready,end_stop_N=float(y[-1,10]),end_depth_mm=float(y[-1,16]))
    write(plan.parent/(target.name+'.json'),doc)
    print(target.name,k,prefix,'old/new',[(round(max(a['peak_N']),3),round(max(a['peak100_N']),3),round(a['over30_ms'],2))for a in [doc['before'],doc['actual']]],
        'events',len(doc['events']),'load',round(doc['end_stop_N'],2),'clear',ready)
def inspect_pilot(u,name,label):
    check=正转短段.review
    if name=='stroke':
        from 单次做功 import observer
        check=procedure(check,measure=observer())
    return check(u,name,label)

def main(u,op,name,*args):
    if op=='build':
        短段.make(u,name,policy(u,name));return
    if op=='plan':
        procedure(末段预选.select,policy=policy)(u,name)
        短段.make(u,name,policy(u,name));return
    if op=='summary':
        procedure(同批检查.check_finished,select=procedure(末段预选.select,policy=policy),assess=inspect_pilot)(u,name)
        return
    if op=='pilot':
        t,a,b=args
        短段.row(u,name,t,int(a),int(b));return
    if op=='metrics':
        t,a,b=args
        procedure(短段.result,raw=正转短段.samples(u))(u,name,t,int(a),int(b))
        inspect_pilot(u,name,'_'.join(args));return
    assert op in ('run','read')
    group,key,j=args
    (launch if op=='run'else review)(u,group,key,int(j),name)
if __name__=='__main__':assert __debug__;main(Path(sys.argv[1]).resolve(),*sys.argv[2:])
