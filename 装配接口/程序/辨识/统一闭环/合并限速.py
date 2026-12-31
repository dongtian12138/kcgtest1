"""Isolated, ungraded change to a single function of torque and finger
risk. At the old limit the two normalized demands each could reach 1.
Compare with their Euclidean norm limited to 1. No revised gain, contact
parameter, model state or control threshold. Stop on a negative result."""
from 支点 import *
import numpy as np,ctypes,datetime
from 片段外推 import prior
from 保护回读 import sample
from 受力全窗 import worst,raw,COLS
from 续到撤手 import once,run
from 单次做功 import observer
from 末段判读 import receipt
import 名义可用传矩,短段
def get(u,p,k,n,meta):
    a=sample(p/k,u/'统一闭环/复探冷存/清单.json',(p/k).relative_to(u).as_posix(),n)
    assert hashlib.sha256(a.view('u1')).hexdigest()==meta['streams'][k]
    return a
def force(y):
    x=y[:,COLS]
    return dict(peak_N=x.max(0).tolist(),avg100_N=[worst(k,100)[0]for k in x.T],
        exposure_ms=float((x.max(1)>30.).sum()/7.68))
def patch(u):
    base=名义可用传矩.policy(u,'stroke')
    s=read(BASE.parent/'G14/统一登记.json')
    assert {k:hashlib.sha256(x.encode()).hexdigest()for k,x in base.items()}==s['controller_delta']
    k='finish/continuous.cpp'
    base[k]=once(base[k],'                    if(demand>P)fraction=std::min(fraction,P/demand);',
        '''                    // One continuous speed budget. No change at zero effort.
                    fraction/=std::hypot(1.,fraction*demand/P);''')
    return base
def series(u,version):
    assert version=='G14'
    reg=BASE.parent/version/'统一登记.json'
    label='coupled_norm'
    root=u/'统一闭环';data=[];d=OUT/'合并限速'/version;d.mkdir(exist_ok=True,parents=True)
    for row in read(reg)['cases']:
        t=row['tag'];f,y,changed=prior(t)
        assert not changed
        group=f.parent.relative_to(OUT).as_posix()
        p=root/group/f.stem/'记录';z=get(u,p,'2.f64',22,y);logs=table(p/'trace.csv.forces')
        # -1 is an overlapping measurement of the last 3 s within 488.
        assert logs[-1]['index']=='-1'and logs[-2]['index']=='488'
        assert abs(float(logs[-1]['t1'])-float(logs[-2]['t1']))<1.e-6
        logs=logs[:-1]
        assert len(z)==y['full_steps']==sum(int(r['steps'])for r in logs)
        assert sha(p/'trace.csv.forces')==y['streams']['trace.csv.forces']
        values=z[:,COLS]
        boundaries=np.cumsum([int(r['steps'])for r in logs])
        starts=[int(r['index'])for r in logs if int(r['act'])==6]
        rev=table(p/'trace.csv.policy')
        for span in (0,100):
            a,b,c=max(worst(r,span)for r in values.T)
            assert abs(a-max(y['high_N']if not span else y['mean100_N']))<1.e-7
            where=int(np.argmax(values[b:c].max(1)))+b
            action=int(logs[int(boundaries.searchsorted(where,side='right'))]['index'])
            j=max(s for s in starts if s<=action)
            assert j<=action<=j+5
            i0=sum(int(i['steps'])for i in logs if 0<=int(i['index'])<j)
            i1=sum(int(i['steps'])for i in logs if 0<=int(i['index'])<=j+5)
            approved=bool(y['opening']and y['opening']['turn']==j)
            n=y['initial']['rev']+sum(r['record']=='turn' and float(r['command_deg'])<0 and int(r['index'])<j for r in rev)
            checkpoint=p/f'trace.csv.at_{j}'
            info=dict(name=t,key=f.stem,group=group,source=sha(f),saved_state=sha(checkpoint),main=j,
                  span_ms=span,reference_N=a,origin=y['initial']['stage'],act=action,begin=i0,end=i1,
                  reverse=n,approved=approved,alert=sum(int(v['event'])>0 and j<=int(v['index'])<=j+5 for v in y['alarm']),
                  baseline=force(z[i0:i1]))
            data.append(info)
        del z,values
    selected=[]
    for ms in [0,100]:
        w=max((q for q in data if q['span_ms']==ms),key=lambda v:v['reference_N'])
        if not any((q['name'],q['main'])==(w['name'],w['main'])for q in selected):selected.append(w)
    m=短段.make(u,label,patch(u))
    intent=dict(parent=sha(reg),name=label,commands=read(m.parent/'原提案.json'),source=sha(Path(__file__)),inputs=data,
             trials=selected,rule='Worst instantaneous and worst 100 ms peak over five earlier-start records. Preserve permits and withdrawals, reduce peaks without increasing exposure, no new alarm. No promotion on a failed check.',scored=False)
    dest=d/'设计.json'
    if not dest.exists():write(dest,intent)
    assert read(dest)==intent
    print([(x['name'],x['main'],x['span_ms'],x['reference_N'],x['approved'],x['alert']) for x in selected])
def spec(u,v,n):
    f=OUT/'合并限速'/v/'设计.json';z=read(f);a=z['trials'][n];t=a['name'];j=a['main']
    assert z['parent']==sha(BASE.parent/v/'统一登记.json')and z['source']==sha(Path(__file__))
    home=u/'统一闭环';m=home/'实验'/z['name']/'模型';ref=home/a['group']/a['key']/'记录'
    assert sha(OUT/a['group']/(a['key']+'.json'))==a['source']
    assert sha(ref/f'trace.csv.at_{j}')==a['saved_state']
    assert read(m.parent/'原提案.json')==z['commands']
    assert all(sha(m/k)==h for k,h in read(m.parent/'build.json')['source'].items())
    folder=home/'加力对照'/z['name']/(a['key']+'_'+str(j))
    return f,a,m,ref,folder
def experiment(u,v,n):
    f,a,m,ref,d=spec(u,v,n);t=a['name'];j=a['main'];root=d/t
    assert logbelow(u)>12 and not(d/'记录').exists()
    p=u/'统一闭环/同握反证/G11/来源'/str(a['origin'])/t
    assert sha(p/'manifest.json')==read(ref/'receipt.json')['source']
    source=read(p/'manifest.json');objects={}
    for k in ['start/live.mjb','start/arm.mjb','start/carry.npz','input.json','harness.json','wire_contact.json',
        'finish/request.json','pickup/prefix.json','pickup/depth.npz',f'finish/trajectory.csv.at_{j}']:
        state='at_'in k
        r=(ref/f'trace.csv.at_{j}') if state else p/k
        objects[k]=sha(r)
        assert objects[k]==(a['saved_state'] if state else source[k])
        dest=root/k;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.symlink_to(r)
        assert sha(dest)==objects[k]
    write(root/'manifest.json',objects)
    sys.path[:0]=[str(m/'finish'),str(m)]
    import drive
    signal=hashlib.sha256(drive.residual().tobytes()).hexdigest()
    write(d/'输入.json',dict(plan=sha(f),row=n,at=j,initial=sha(root/'manifest.json'),signal=signal,created=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    os.environ.update(J35_SLICE=str(a['reverse']*16),J35_LAST_SLICE=str(j+5))
    os.chdir(m);run(m,root,d/'记录',j)
    assert not ctypes.CDLL(None).fflush(None)
def check(u,v,n):
    f,a,m,ref,d=spec(u,v,n);p=d/'记录';plan=read(d/'输入.json');j=a['main']
    assert read(p/'receipt.json')['source']==plan['initial'] and not read(p/'run.json')['warnings']
    h=read(OUT/a['group']/(a['key']+'.json'))
    y=get(u,ref,'2.f64',22,h)[a['begin']:a['end']]
    x=raw(p/'2.f64',22);z=raw(p/'thread.f64',18);g=get(u,ref,'trace.csv.guard',78,h);w=raw(p/'trace.csv.guard',78)
    assert force(y)==a['baseline']and abs(x[0,0]-y[0,0])<1.e-9
    nt=min(len(x),len(y));dif=np.flatnonzero((x[:nt]!=y[:nt]).any(1))
    k=int(dif[0])if len(dif) else nt
    b=int(np.searchsorted(g[:,0],w[0,0]));g=g[b:];m0=min(len(g),len(w));q=np.flatnonzero((g[:m0]!=w[:m0]).any(1))
    k0=int(q[0])if len(q)else m0
    assert k>=32 and k0>0 and np.array_equal(y[:k],x[:k])
    heads={t:table(p/('trace.csv.'+t))for t in ('qualification','regrasp','reserve','preload','gap','forces','events')}
    qty=sum(int(b['steps'])for b in heads['forces']if j<=int(b['index'])<=j+5)
    assert qty>0
    truth=observer()(p,p/'receipt.json');decision=receipt(heads,truth)
    r=decision['permitted'];end=heads['forces'][-1]
    ok=bool(r and end['index']=='-1'and int(end['steps'])==23040 and (z[-23040:,10]>0).all()and (z[-23040:,9]>0).all()
            and not x[-23040:,[4,10,16]].any()and not x[:,[9,15,21]].any()and not (p/'cable_hand.f64').stat().st_size)
    actual=force(x[:qty]);before=a['baseline'];no_increase=all(max(actual[t])<=max(before[t])for t in ['peak_N','avg100_N'])and actual['exposure_ms']<=before['exposure_ms']
    output=dict(case=a,observed=actual,register=sha(f),setup=sha(d/'输入.json'),stream=sha(p/'receipt.json'),
         matching_forces=k,matching_packets=k0,score=False,approval=r,holds=ok,reaction=float(z[-1,10]),depth=float(z[-1,16]),
         warnings=heads['events'],proof=truth,advanced=not heads['events'] and (not a['approved'] or ok) and no_increase,
         no_pressure_false_positive=not r or ok)
    write(f.parent/(str(n)+'.json'),output)
    print(a['name'],k,k0,actual,'hold',ok,'alarms',len(heads['events']),'advance',output['advanced'])
if __name__=='__main__':
    assert __debug__;u=Path(sys.argv[1]).resolve();v=sys.argv[2]
    if sys.argv[3]=='plan':series(u,v)
    else:{'run':experiment,'check':check}[sys.argv[3]](u,v,int(sys.argv[4]))
