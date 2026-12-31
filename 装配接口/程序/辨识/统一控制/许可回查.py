"""Same-start bound check for late regrips and independent final records.
Separates trial decisions from physical reactions never supplied as inputs."""
from pathlib import Path
import sys,numpy as np
from 比对实参 import sha,read,write,report
from 同握验算 import table,digest,stats,raw
def identity(U,v,tag,branch,save=True):
    a=U/v/'新策略/联试整程/整程'/tag;dest=U/'同握'/v/tag/branch/'记录';key={'renew':'复握','ordered':'顺序'}[branch]
    folder=report/v/'同握'/tag;reg=folder/(key+'登记.json');src=read(reg)
    at=src['station'];end=at+5
    assert src['start']==sha(a/f'finish/trajectory.csv.at_{at}')
    prev=read(report/v/'地面/整程'/(tag+'.json'))
    assert not prev['mechanical_observation'] and prev['receipt']['trial_manifest']==sha(a/'manifest.json')
    context=table(a/'finish/trajectory.csv.forces')
    first=sum(int(d['steps'])for d in context if 0<=int(d['index'])<at)
    last=sum(int(d['steps'])for d in context if 0<=int(d['index'])<=end)
    prefix=round(float(context[0]['t0'])*1920)
    assert last>first and last==next(int(q['step'])for q in prev['qualification']if int(q['turn'])==at)
    signals={'thread.f64':('finish/m2_steps.f64',18,1),'trace.csv.poses':('finish/trajectory.csv.poses',31,1),
      'trace.csv.mesh':('finish/trajectory.csv.mesh',4,1),'trace.csv.guard':('finish/trajectory.csv.guard',78,32),
      'trace.csv.sensing':('finish/trajectory.csv.sensing',14,32),'2.f64':('2.f64',22,1),
      'bearing.f64':('bearing.f64',9,1),'pressure.f64':('pressure.f64',12,1)}
    tests={}
    for k,(path,w,stride)in signals.items():
        root=a if '/'in path else a.with_name(tag+'-meter')
        trim=prefix if k=='bearing.f64'else 0
        r=raw(root/path,w)[trim+first//stride:trim+last//stride]
        s=raw(dest/k,w)[:len(r)]
        assert r.shape==s.shape,(k,r.shape,s.shape)
        if digest(r)!=digest(s):
            row=int(np.flatnonzero(np.any(r!=s,axis=1))[0]);raise AssertionError((k,row,stride,row*stride+first))
        tests[k]=dict(sha=digest(r),n=len(r))
    event=table(dest/'trace.csv.gap')[0]
    assert int(event['open'])==end
    if branch=='renew':
        assert event['reacquire']=='1'and event['repeated']=='1'and event['permit']=='0'and event['clear']=='0'
    if branch=='ordered':
        assert event['permit']=='0' and event['repeated']=='0' and event['reacquire']=='0'
        assert prev['gap'][-1]['permit']=='1'and prev['pair'][-1]['opposite']=='1'
    result=dict(tag=tag,version=v,code=sha(Path(__file__)),study=sha(reg),intent=key,steps=last-first,first_step=first,source=prev['receipt']['trial_manifest'],
      contact=tests,original=prev['gap'][-1],changed=event,from_tray=False,mechanical_score=False,
      unchanged_controls_before_regrasp=True,diagnostic=True)
    print(v,tag,key,first,last,last-first,len(tests),'signals identical',event,flush=True)
    if save:write(folder/(key+'前缀.json'),result)
def full(U,v,tag,branch):
    key={'renew':'复握','ordered':'顺序'}[branch]
    folder=report/v/'同握'/tag;home=U/'同握'/v/tag/branch;dst=home/'记录'
    r=read(folder/(key+'前缀.json'));commit=read(folder/(key+'登记.json'))
    assert r['study']==sha(folder/(key+'登记.json')) and r['code']==sha(Path(__file__))
    for k,x in r['contact'].items():
        w={'thread.f64':18,'trace.csv.poses':31,'trace.csv.mesh':4,'trace.csv.guard':78,'trace.csv.sensing':14,
           '2.f64':22,'bearing.f64':9,'pressure.f64':12}[k]
        assert digest(raw(dst/k,w)[:x['n']])==x['sha']
    b=stats(home,commit['station'])
    gap=table(dst/'trace.csv.gap')
    assert gap[0]==r['changed']
    phys=raw(dst/'thread.f64',18);press=raw(dst/'2.f64',22)
    assert len(phys)==len(press)==b['steps']
    assert not (phys[:,13]!=0.).any()
    q=dict(active_stop=int((phys[:,10]>0).sum()),peak_stop_N=float(phys[:,10].max()),start=commit['station'],final_mm=float(phys[-1,16]),decision=b,
            unscored=True,work=sha(Path(__file__)),prefix=sha(folder/(key+'前缀.json')),record=sha(dst/'run.json'),records=gap)
    if b['departure']:
        last=table(dst/'trace.csv.forces')[-1]
        assert last['index']=='-1'and int(last['steps'])==23040
        s=phys[-23040:];y=press[-23040:]
        q['hold']=dict(min_thread_N=float(s[:,9].min()),min_stop_N=float(s[:,10].min()),samples=len(s),
                       held_steps=int(((s[:,9]>0)&(s[:,10]>0)).sum()),hand_steps=int(np.any(y[:,[4,10,16,9,15,21]]>0,axis=1).sum()))
    write(folder/(key+'结果.json'),q)
    print(v,tag,'final',q['final_mm'],'granted',b['authorized'],'events',len(b['events']),'peak',b['peak_N'],b['peak_100ms_N'],q.get('hold'),flush=True)
if __name__=='__main__':
    assert __debug__
    (full if '--final'in sys.argv else identity)(Path(sys.argv[1]),*sys.argv[2:5])
