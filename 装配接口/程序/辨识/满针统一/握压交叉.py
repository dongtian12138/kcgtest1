"""Two successive power strokes, two pressure choices at each stroke.
No strike can be substituted into a primary grade. Rows with the same
prefix start from the same integration checkpoint, including sensors.
Compare through the *same* assessment action, even on early protection."""
from 进度 import *
from 试段 import control
from 起扣复现 import pilot
from 封存 import sample
from 起点与独立整程 import diff

def ranges(r,j,last):
    offset=0;z={}
    for p in r:
        k=int(p['index'])
        if k<0:continue
        n=int(p['steps'])
        if j<=k<=last:
            assert k not in z
            z[k]=slice(offset,offset+n)
        offset+=n
    assert sorted(z)==list(range(j,last+1))
    return z

def report(v,t,mode,first,j,last):
    p,g,o=paths(v,t)
    assert j==first+15 and last==j+5
    main=read(o/'整程.json');r0=read(o/'登记.json')
    assert main['short_verified'] and main['record']==sha(p/'result.json')
    spec0=spec(v);code=spec0['assembly']['finish/continuous.cpp']
    alt=hashlib.sha256(control(v,mode).encode()).hexdigest()
    assert r0['controller']==code!=alt
    full=Path('试段')/mode/f'{t}_{first}_{last}'
    second=Path('试段')/mode/f'{t}_{j}_{last}'
    reverse=Path('同抓')/mode/'exact'/f'{t}_{j}_{last}'
    seals={};results=[];peers={};reg0=read(p/'manifest.json')
    for name,src in [('original_original',None),('original_variable',second),('variable_variable',full),('variable_original',reverse)]:
        parent,child=name.split('_')
        origin=(p/'finish'/f'trajectory.csv.at_{j}')if parent=='original'else (D/v/full/'记录'/f'trace.csv.at_{j}')
        request=sha(origin)
        if src is None:
            assert request==reg0[f'finish/trajectory.csv.at_{j}']
            table=p/'finish/trajectory.csv'
            force=sample(v,t,'监测/2.f64',22)
            assert hashlib.sha256(memoryview(force)).hexdigest()==read(o/'指力口径.json')['channels']['finish']['digest']
            guard=sample(v,t,'主试/finish/trajectory.csv.guard',78)
            assert hashlib.sha256(memoryview(guard)).hexdigest()==reg0['finish/trajectory.csv.guard']
            proof=sha(o/'整程.json')
        else:
            root=D/v/src;d=root/'记录';doc=(O/v/src).with_suffix('.json')
            test=read(doc);meta=read(root/'登记.json');proof=sha(doc)
            assert meta['program']['program']==(alt if child=='variable' else code)
            assert meta['program']['base']==sha(O/v/'定版.json')
            receipt=read(d/'receipt.json')
            assert receipt['registration']==sha(root/'登记.json') and not (receipt['scored']or meta['scored'])
            if src==reverse:
                assert meta['signals'][f'finish/trajectory.csv.at_{j}']==request
                assert test['receipt']==sha(d/'receipt.json') and not test['scored']
            else:
                assert test['inputs']==receipt['registration']and not test['score']
                k=meta['start']
                assert meta['inputs'][f'finish/trajectory.csv.at_{k}']==reg0[f'finish/trajectory.csv.at_{k}']
            table=d/'trace.csv';force=pilot(v,d/'2.f64',22);guard=pilot(v,d/'trace.csv.guard',78)
            if src!=reverse:
                for x,key in ((force,'2.f64'),(guard,'trace.csv.guard')):
                    assert hashlib.sha256(memoryview(x)).hexdigest()==test['streams'][key]['sha']
        data=lambda k:lines(Path(str(table)+'.'+k))
        rows=data('forces')
        span=ranges(rows,j,last);profile=next(x for x in data('regrasp')if int(x['turn'])==j)
        record=next(x for x in data('qualification')if int(x['turn'])==j)
        alarms=[x for x in data('events')if j<=int(x['index'])<=last and int(x['event'])>0]
        snapshots=guard[guard[:,1]==j]
        tips=force[span[j]];first_input=snapshots[0,:43]
        if parent not in peers:
            peers[parent]=(request,first_input.copy(),tips.copy())
        else:
            station,inp,oldtips=peers[parent]
            assert request==station and np.array_equal(first_input,inp)
            common=diff(tips,oldtips)
            assert common>0
            seals[parent]=dict(state=request,packet=hashlib.sha256(first_input.tobytes()).hexdigest(),n=common)
        phases={}
        for step in [j,j+2]:
            bounded=force[span[step]];x=bounded[:,[19,13,7]]
            q=guard[guard[:,1]==step]
            assert len(q)and len(x)>=768
            i,h=map(int,np.unravel_index(x.argmax(),x.shape))
            tau=bounded[:,[20,14,8]].sum(1)*.001
            mean=np.cumsum(np.vstack([np.zeros((1,3)),x]),axis=0)
            phase=next(a for a in rows if int(a['index'])==step)
            phases[str(step)]=dict(peak_N=x.max(0).tolist(),peak100_N=((mean[768:]-mean[:-768])/768.).max(0).tolist(),
                max_at_s=(i+1)/7680.,finger=h+1,max_torque_Nm=float(tau.max()),at_force_peak_Nm=float(tau[i]),
                start_mm=float(phase['depth0']),end_mm=float(phase['depth1']),max_stop_N=float(phase['max_stop']),
                min_reference_N=float(q[:,77].min()),max_risk_N=float(q[:,58:61].max()),
                peak_arm_s=float(q[q[:,58:61].max(1).argmax(),3]),alert_s=float(q[q[:,71]>0,3][0])if (q[:,71]>0).any()else None)
        region=force[span[j].start:span[last].stop]
        z=dict(name=name,driver=code if child=='original' else alt,source=proof,phases=phases,station=request,
            peak_N=region[:,[19,13,7]].max(0).tolist(),fixture=int(np.sum((region[:,[21,15,9]]>0).any(1))),
            alarms=alarms,eligible=profile['release']=='1',decision=profile,qualification=record)
        results.append(z)
        print(name,np.round(z['peak_N'],2),len(alarms),z['eligible'],[(k,round(max(a['peak_N']),3),round(a['max_stop_N'],3)) for k,a in phases.items()])
    assert len(seals)==2 and len({x['state'] for x in seals.values()})==2
    note=dict(v=v,t=t,mode=mode,first=first,change=j,through=last,scored=False,states=seals,
         comparisons=results,observer=sha(Path(__file__)))
    write(O/v/'握压交叉'/(t+'_'+str(j)+'.json'),note)
    print('common',[(k,x['n'])for k,x in seals.items()])
if __name__=='__main__':assert __debug__;report(*sys.argv[1:4],*map(int,sys.argv[4:]))
