"""Replay already completed grasps of a new full trial in isolated storage.
No simulator state, pressure or pose is written back to the full trial.
Choose windows by a rule common to all five cases. Never count these as runs."""
from 支点 import *
from 正转短段 import measure
from 末段判读 import receipt
from 受力全窗 import worst
from 保护回读 import sample
from 指令与驱动 import raw
from 同握验算 import digest
from 续到撤手 import run
from 运动测矩 import test as moment_pass
from 同握估计 import policy
import numpy as np,datetime,ctypes
def root(u,v):return u/'统一闭环/同握反证'/v
def pick(u,v,t,rule):
    f=u/v/'新策略/联试整程/整程'/t/'finish'
    tab=lambda n:table(f/('trajectory.csv.'+n))
    turns={int(z['turn']):int(z['open'])for z in tab('regrasp')}
    strokes=[r for r in tab('forces') if int(r['index'])>=0]
    def index_before(k):
        return max((j for j in turns if j<=k<=turns[j]),default=None)
    j=None
    if rule=='guard':
        j=next((index_before(int(x['index']))for x in tab('events')if int(x['event'])>0),None)
    elif rule=='loaded':
        j=next((index_before(int(x['index']))for x in strokes if float(x['max_stop'])>0),None)
    elif rule=='opportunity':
        rows=moment_pass(u,v,t)
        j=next((a['turn']for a in rows if a['condition']['peak']),None)
    elif rule=='near':
        viable=[a for a in moment_pass(u,v,t)if not a['continuous_load']]
        if viable:j=max(viable,key=lambda a:a['calculated']['unfiltered'])['turn']
    else:raise KeyError(rule)
    if j is None:return None
    start=sum(int(a['steps'])for a in strokes if int(a['index'])<j)
    turn_end=sum(int(a['steps'])for a in strokes if int(a['index'])<=j+1)
    reserved=next(z for z in tab('reserve')if int(z['turn'])==j)
    prev=[q for q in tab('policy')if q['record']=='turn'and int(q['index'])<j]
    reverse=sum(float(q['command_deg'])<0 for q in prev)
    station=f/('trajectory.csv.at_'+str(j))
    return dict(tag=t,stage=j,open=turns[j],offset=start,stable_prefix=turn_end-start,rev=reverse,active=reserved['active']=='1',
           station=sha(station),pressure=float(next(x['min_stop']for x in strokes if int(x['index'])==turns[j])))
def source(u,v,t,j):
    # Copy the one state, not future actions, outcome or any signal log.
    dst=root(u,v)/'来源'/str(j)/t;area=u/v/'新策略/联试整程/整程'/t
    h=read(area/'manifest.json')if (area/'manifest.json').exists()else {}
    names=['input.json','harness.json','wire_contact.json','pickup/prefix.json','pickup/depth.npz','start/live.mjb','start/arm.mjb',
           'start/carry.npz','finish/request.json','finish/trajectory.csv.at_'+str(j)]
    dst.mkdir(parents=True,exist_ok=True);d={}
    for key in names:
        old=area/key;new=dst/key
        if not new.is_file():
            new.parent.mkdir(exist_ok=True,parents=True)
            if old.exists():
                if key=='start/live.mjb':shutil.copy2(old,new)
                else:new.symlink_to(old)
            else:
                sys.path.insert(0,str(W/'管理'))
                from 统一结果封存 import unpack
                assert h
                row=read(u/v/'冷存'/t/'索引.json')['主试/'+key]
                with new.open('xb')as output:unpack(row,output)
        d[key]=sha(new)
        if h:assert h[key]==d[key]
        else:assert d[key]==sha(old)
    f=dst/'manifest.json'
    if not f.exists():write(f,d)
    assert read(f)==d
    return dst
def prepare(u,v,name,rule,t,extra):
    p=pick(u,v,t,rule)
    if not p:return None
    j=p['stage'];last=p['open']+15*extra
    assert last<479
    # If more than one selection rule identifies the same window,
    # reuse that result. Every policy is still simulated independently.
    ident=f"{t}_{j}_{last}";dst=root(u,v)/name/ident
    m=u/'统一闭环/实验'/name/'模型';plan=OUT/'同握反证'/v/name/(ident+'_登记.json')
    assert read(m.parent/'原提案.json')=={k:hashlib.sha256(vv.encode()).hexdigest()for k,vv in policy(u,name).items()}
    if plan.exists():assert read(plan)['selection']==p and read(plan)['model']==sha(m.parent/'build.json')
    else:
        src=source(u,v,t,j)
        assert sha(src/'finish'/f'trajectory.csv.at_{j}')==p['station']
        write(plan,dict(name=name,selection=p,rule=rule,last=last,identity=ident,source=sha(src/'manifest.json'),
                model=sha(m.parent/'build.json'),controller=read(m.parent/'原提案.json'),code=sha(Path(__file__)),
                created=datetime.datetime.now(datetime.timezone.utc).isoformat(),scored=False))
    return plan
def launch(u,v,name,ident):
    path=OUT/'同握反证'/v/name/(ident+'_登记.json');job=read(path)
    data=job['selection'];t=data['tag'];j=data['stage'];src=source(u,v,t,j)
    assert job['source']==sha(src/'manifest.json')and job['code']==sha(Path(__file__))
    d=root(u,v)/name/ident/'记录';m=u/'统一闭环/实验'/name/'模型'
    assert not d.exists()and job['model']==sha(m.parent/'build.json') and logbelow(u)>10.
    os.environ.update(J35_SLICE=str(data['rev']*16),J35_LAST_SLICE=str(job['last']))
    os.chdir(m)
    run(m,src,d,j)
    assert not ctypes.CDLL(None).fflush(None)
def report(u,v,name,ident):
    out=OUT/'同握反证'/v/name;plan=out/(ident+'_登记.json');job=read(plan)
    data=job['selection'];t=data['tag'];j=data['stage']
    d=root(u,v)/name/ident/'记录';r=read(d/'run.json')
    trial=u/v/'新策略/联试整程/整程'/t;f=trial/'finish'
    meter=trial.with_name(t+'-meter')
    info=read(d/'receipt.json');assert not info['scored']and info['build']==job['model']
    status={k:table(d/('trace.csv.'+k)) for k in ('forces','reserve','qualification','regrasp','preload','gap','events','departure') if (d/('trace.csv.'+k)).exists()}
    z=raw(d/'thread.f64',18);y=raw(d/'2.f64',22)
    assert len(z)==len(y) and not r['warnings']
    windows={}
    for source0,test0,width,stride in [('监测/2.f64','2.f64',22,1),('主试/finish/m2_steps.f64','thread.f64',18,1),
          ('主试/finish/trajectory.csv.guard','trace.csv.guard',78,32),('主试/finish/trajectory.csv.sensing','trace.csv.sensing',14,32),
          ('主试/finish/trajectory.csv.poses','trace.csv.poses',31,1)]:
        prefix,rel=source0.split('/',1)
        q=(meter if prefix=='监测'else trial)/rel
        old=sample(q,u/v/'冷存'/t/'索引.json',source0,width)
        new=raw(d/test0,width);first=data['offset']//stride;stop=(data['offset']+data['stable_prefix'])//stride
        expected=stop-first
        ref=old[first:first+len(new)];n=min(len(ref),len(new))
        bad=np.flatnonzero((ref[:n].view('u8')!=new[:n].view('u8')).any(axis=1))
        k=int(bad[0])if len(bad)else n
        assert k>=expected,(t,j,test0,k,expected)
        windows[test0]=dict(offset=first,minimum=expected,same=k,actual=digest(new),prefix=digest(new[:k]))
    from 回读测功 import observe
    proof=(observe if name=='handoff'else measure)(d,d/'receipt.json')
    state=receipt(status,proof)
    issued=state['permitted']
    if issued:
        assert any(v['turn']==issued['turn']and v['actual_permit'] for v in proof['data'])
    last=status['forces'][-1];w=slice(-23040,None);x=y[:,[19,13,7]]
    clean=bool(issued and last['index']=='-1' and int(last['steps'])==23040 and
      (z[w,9]>0).all()and(z[w,10]>0).all()and not y[w][:,[4,10,16,9,15,21]].any()and not (d/'cable_hand.f64').stat().st_size)
    result=dict(trial=sha(plan),reader=sha(Path(__file__)),tag=t,turn=j,streams=windows,lib=info['lib'],classification=state,
         final_code=r['code'],reason=r['decision'],local_hold=clean,armed=proof['data'],events=status['events'],
         count=len(y),peak_N=x.max(0).tolist(),peak100_N=[worst(x[:,i],100)[0]for i in range(3)],
         fixture_steps=int((y[:,[21,15,9]]>0.).any(1).sum()),hand_wire=(d/'cable_hand.f64').stat().st_size,
         final_depth_mm=float(z[-1,16]),final_stop_N=float(z[-1,10]),as_full_course=False)
    write(out/(ident+'.json'),result)
    print(ident,name,issued,clean,len(status['events']),np.round(result['peak_N'],2),np.round(result['peak100_N'],2),
       'end',round(z[-1,16],5),round(z[-1,10],2),'prefix',windows['2.f64']['same'])
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]);op,v,name=sys.argv[2:5]
    if op=='select':
        rule=sys.argv[5];extra=int(sys.argv[6])
        for t in (sys.argv[7:] or [x['tag']for x in read(BASE.parent/v/'统一登记.json')['cases']]):
            p=prepare(u,v,name,rule,t,extra)
            if p:print(rule,p.stem)
    elif op=='run':launch(u,v,name,sys.argv[5])
    elif op=='read':report(u,v,name,sys.argv[5])
    else:raise ValueError(op)
