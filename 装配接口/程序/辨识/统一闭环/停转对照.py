"""One alternative to the common speed budget, never included in its
registered score. Can the positive charging increment stay zero during
the post-rotation pause at the existing grip? Select the largest measured
transition and whole-stroke peaks in the control group, before testing."""
from 支点 import *
from 单次做功 import observer
from 指令与驱动 import raw
from 同握验算 import digest
from 受力全窗 import worst,COLS
from 末段判读 import receipt
from 续到撤手 import once
from 检验汇报 import stress
import 短段,numpy as np,ctypes
def edges(p):
    g=raw(p/'trace.csv.guard',78)
    f=raw(p/'2.f64',22)[:,COLS]
    off=int(g[0,0])-round(g[0,3]*7680)
    checks=[]
    for event in table(p/'trace.csv.preload'):
        j=int(event['turn'])
        s=g[(g[:,1]==j+1)&(g[:,2]==0.)]
        if not len(s)or s[0,7]!=1. or np.any(s[:,8]>0.) or np.any(s[:,70]>0.):continue
        q=np.maximum(s[:,64:67]-s[:,19:22],0).sum(0)
        start=int(s[0,0]-off-1);end=int(s[-1,0]-off-1)+768
        assert 0<=start<end<=len(f)
        checks.append(dict(turn=j,positive_mrad=(1000*q[::-1]).tolist(),
             transition_N=float(np.max(f[start:end])),transition_step=start+int(f[start:end].max(1).argmax())))
    return dict(peak_N=float(f.max()),peak100_N=max(worst(w,100)[0]for w in f.T),
          over_ms=float((f.max(1)>30.).sum()/7.68),paused=checks)
def plan(u,v):
    import 名义可用传矩
    reg=BASE.parent/v/'统一登记.json'
    s=read(reg);m=名义可用传矩.policy(u,'stroke')
    assert s['controller_delta']=={k:hashlib.sha256(w.encode()).hexdigest()for k,w in m.items()}
    t='finish/continuous.cpp'
    m[t]=once(m[t],'            double drive_fraction=1.;',
        '''            // Carry the shared speed budget through the braked hold.
            // Only positive increments in the same contact phase are affected.
            double drive_fraction=(flat && mode==0 && close && j==release.station+1)?0.:1.;''')
    label='quiet_share';root=u/'统一闭环';obs=[]
    for a in stress(v):
        if not a['primary']:continue
        for changed in [False,True]:
            group='残差换相/'+v if changed else '实验/stroke'
            key=a['plan']['name'];p=root/group/key/'记录'
            doc=edges(p);ref=max(a['peak_N']) if changed else a['ref_peak']
            assert abs(ref-doc['peak_N'])<1.e-7
            obs.append(dict(group=group,phase=changed,key=key,station=a['plan']['station'],
               reference=digest(raw(p/'2.f64',22)),**doc))
    value=lambda z:max([w['transition_N']for w in z['paused']]+[0.])
    start=max(obs,key=value);other=max(obs,key=lambda x:x['peak_N'])
    candidates=[start]if start==other else [start,other]
    n=短段.make(u,label,m)
    record=dict(selection='maximum from pause entry through first 100 ms of probe, then largest overall peak',
       study=v,registry=sha(reg),driver=sha(Path(__file__)),cases=obs,tests=candidates,label=label,
       proposal=read(n.parent/'原提案.json'),baseline=s['controller_delta'],scored=False,
       screen='Only advance if existing release and load remain, both peaks and exposure do not increase, and at least one peak falls.')
    out=OUT/'停转联动'/v/'设计.json'
    if not out.exists():write(out,record)
    assert read(out)==record
    print([(x['group'],x['key'],round(value(x),2),round(x['peak_N'],2))for x in candidates])
def paths(u,v,i):
    f=OUT/'停转联动'/v/'设计.json';x=read(f);a=x['tests'][i]
    assert sha(Path(__file__))==x['driver']and sha(BASE.parent/v/'统一登记.json')==x['registry']
    if i:assert read(f.parent/(str(i-1)+'.json'))['advanced']
    base=u/'统一闭环';d=base/'实验'/x['label'];model=d/'模型'
    assert read(d/'原提案.json')==x['proposal']
    assert all(sha(model/k)==h for k,h in read(d/'build.json')['source'].items())
    return f,x,a,d,base/a['group']/a['key']/'记录'
def experiment(u,v,i):
    f,x,a,d,old=paths(u,v,i)
    sys.path[:0]=[str(d/'模型/finish'),str(d/'模型')]
    import drive
    w=drive.residual();h=read(OUT/'残差换相'/v/'设计.json')
    assert digest(w)==h['original']
    if a['phase']:
        w=np.ascontiguousarray(np.roll(w.reshape(-1,6),h['six_col_offset'],axis=0).reshape(w.shape))
        assert digest(w)==h['alternate']
    uses=[]
    def stimulus():
        uses.append(1)
        return w.copy()
    drive.residual=stimulus
    s,t,j,k=a['key'].split('_')
    短段.row(u,x['label'],s+'_'+t,int(j),int(k))
    assert uses==[1]
    write(d/a['key']/'扰动记录.json',dict(signal=digest(w),id=i,spec=sha(f)))
def check(u,v,i):
    f,x,a,d,old=paths(u,v,i)
    z=d/a['key']/'记录';sample=read(z.parent/'扰动记录.json');rec=read(z/'receipt.json')
    assert not rec['scored']and not read(z/'run.json')['warnings']
    assert sample['spec']==sha(f)and sample['id']==i
    init=read(z.parent/'登记.json')
    assert init['station']==a['station']and init['proposal']==x['proposal']
    assert digest(raw(old/'2.f64',22))==a['reference']
    g0,g1=[raw(l/'trace.csv.guard',78)for l in [old,z]]
    f0,f1=[raw(l/'2.f64',22)for l in [old,z]]
    n=min(len(g0),len(g1))
    k=int(np.flatnonzero((g0[:n,64:67]!=g1[:n,64:67]).any(1))[0])
    assert k and np.array_equal(g0[:k],g1[:k])and np.array_equal(g0[k,:64],g1[k,:64])
    assert g1[k,2]==0. and g1[k,7]==1. and np.array_equal(np.minimum(g0[k,19:22],g0[k,64:67]),g1[k,64:67])
    j=k*32-32;assert j>0 and np.array_equal(f0[:j],f1[:j])
    rules=observer()(z,z/'receipt.json')
    led={n:table(z/('trace.csv.'+n))for n in ('qualification','reserve','preload','gap','events','regrasp','forces')}
    release=receipt(led,rules)['permitted']
    y=raw(z/'thread.f64',18)
    held=bool(release and led['forces'][-1]['index']=='-1'and int(led['forces'][-1]['steps'])==23040 and
          np.all(y[-23040:,10]>0.)and np.all(y[-23040:,9]>0.)and not f1[-23040:,[4,10,16]].any()
          and not f1[:,[9,15,21]].any()and not (z/'cable_hand.f64').stat().st_size)
    result=edges(z);merit=['peak_N','peak100_N','over_ms']
    better=held and not led['events']and all(result[k]<=a[k]for k in merit) and any(result[k]<a[k]for k in merit[:2])
    write(f.parent/(str(i)+'.json'),dict(spec=sha(f),id=i,baseline=a,actual=result,initial=k,matched=j,
        first_change=int(g0[k,1]),stop=float(y[-1,10]),approval=release,proof=rules,hold=held,
        actuator=rec['lib'],simulation=sha(z/'receipt.json'),signal=sample['signal'],scored=False,
        alerts=led['events'],advanced=bool(better)))
    print(a['key'],k,j,[(p,a[p],result[p])for p in merit],release,held,better)
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v=sys.argv[2];act=sys.argv[3]
    if act=='plan':plan(u,v)
    else:{'run':experiment,'check':check}[act](u,v,int(sys.argv[4]))
