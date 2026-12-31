"""Recount signed turns, local press histories and loading at the end.
The original course is never resumed or altered in this reader."""
from pathlib import Path
import json,sys,hashlib,math,csv
import numpy as np
from 停止旁证 import usable_for_diagnosis
from 比对实参 import report,sha,read,write,canonical
def table(f):
    with f.open()as h:return list(csv.DictReader(h))
def stream(p,w):return np.memmap(p,'<f8',mode='r').reshape(-1,w)
def measure(U,ver,tag):
    e=U/ver/'新策略/联试整程';t=e/'整程'/tag;fin=t/'finish';meter=t.with_name(tag+'-meter')
    target=report/ver;folder=target/'地面';raw=folder/'整程'/(tag+'.json')
    a=read(raw);m=read(t/'manifest.json');b=read(t/'result.json');r=a['receipt']
    assert r['trial_manifest']==sha(t/'manifest.json')and r['trial_result']==sha(t/'result.json')
    assert r['current_input']==sha(t/'input.json')
    assert b['outcome']==a['grade'] and a['checks']==b.get('checks',{})
    v=read(target/'实参.json');u=next(y for y in v['data']if y['name']==tag)
    assert u['input']==r['current_input']and u['fresh']
    usable_for_diagnosis(folder,a)
    assert u['assembly']==a['mission']and u['guard']==a['controller']and u['grade']==a['evaluator']
    nodes=read(t/'harness.json')
    assert nodes['nodes']==33 and nodes['core_count']==32 and nodes['bridge_hz']==1000
    camera=meter/'camera/optics.jsonl'
    pictures=[]
    if camera.exists():
        for item in map(json.loads,camera.read_text().splitlines()):
            v0=next(y for y in a['regrasp']if int(y['open'])==item['read'])
            assert item['compatible']==(v0['views']=='1')
            pictures.append(dict(index=item['read'],elapsed=item['clock'],seen=item['evidence']['status'],clear=item.get('clear'),
               passed=item['compatible'],prior=item.get('prior'),permit=int(v0['release']),channels={k:y.get('minimum_mm')for k,y in item['evidence']['readings'].items()},
               exposure=sha(meter/'camera'/('exposure_'+str(item['read'])+'.npz'))))
    motion=[];steps=r['late'];zero=0;end_mm=None;verified=None;angle=0.;init=None;duration=0.
    if steps:
        schedule=read(fin/'request.json');assert canonical(schedule['actions'])==u['plan']['actions'] and schedule['lib']==u['plan']['compiled']
        f=fin/'trajectory.csv.forces';assert sha(f)==m['finish/trajectory.csv.forces']==a['forces_sha']
        traces=table(f)
        x=stream(fin/'m2_steps.f64',18);q=stream(meter/'2.f64',22)
        assert len(x)==len(q)==steps and m['finish/m2_steps.f64']==sha(fin/'m2_steps.f64')
        assert sha(meter/'2.f64')==read(meter/'summary.json')['stages']['finish']['file_sha256']
        p=0;init=float(traces[0]['spin0']);end=float(traces[0]['spin0'])
        for step in traces:
            i=int(step['index']);mode=int(step['act']);n=int(step['steps'])
            if i<0:continue
            if mode==6:
                cut=q[p:p+n];ct=x[p:p+n]
                normal=cut[:,[5,11,17]]
                empty=int(np.count_nonzero(~np.any(normal>0.,axis=1)));zero+=empty
                assert int(step['no_ring'])==empty
                d0=float(step['depth0']);d1=float(step['depth1'])
                rotate=math.degrees(float(step['spin1'])-float(step['spin0']))
                assert abs(ct[-1,16]-d1)<2.e-6
                item=dict(index=i,first=p,count=n,start_mm=d0,end_mm=d1,feed_mm=d1-d0,degrees=rotate,
                    nominal=schedule['actions'][i][2],peak_N=cut[:,[19,13,7]].max(0).tolist(),peak_contact_N=float(normal.max()),
                    stop_max_N=float(ct[:,10].max()),zero=empty,present_three=int((normal.min(1)>0).sum()))
                motion.append(item)
            p+=n;end=float(step['spin1'])
        assert p==steps
        end_mm=float(x[-1,16]);angle=math.degrees(end-init)
        assert abs(q[-1,3]-end)<2.e-6
        if a['hold']:
            s=q[-23040:];w=x[-23040:]
            stops=w[:,10];thread=w[:,9]
            proof=a['force_check'];assert proof and np.isclose(stops.min(),proof['stop_min_N'],atol=2.e-8,rtol=0)
            assert np.isclose(thread.min(),proof['thread_min_N'],atol=2.e-8,rtol=0)
            no_finger=not np.any(s[:,[4,10,16,9,15,21]])
            nclear=int((~np.any(s[:,[4,10,16,9,15,21]]>0,axis=1)).sum())
            assert (w[:,13]==0).all()
            verified=dict(first=steps-23040,n=23040,no_finger=no_finger,clear_steps=nclear,
                simultaneous=int(((stops>0)&(thread>0)).sum()),min_stopper=float(stops.min()),min_thread=float(thread.min()),
                end_mm=end_mm,withdrawal_mm=a['actual_retreat_mm'],sources=[sha(meter/'2.f64'),sha(fin/'m2_steps.f64')])
            if a['mechanical_observation']:
                assert nclear==verified['simultaneous']==23040 and a['actual_retreat_mm']>0.
    else:assert not a['mechanical_observation']
    show=[key for key,val in a['checks'].items()if not val]
    if a['mechanical_observation']:
        assert show==['pins_and_threads_retained']and not a['passed'] and not a['pin_pairs']and verified
        assert a['native_rc']==0 and a['grade']=='INCOMPLETE'
    record=dict(program=sha(Path(__file__)),tag=tag,version=ver,evidence=sha(raw),trial=r['trial_manifest'],controller=u['controller'],
        motion=motion,first_spin_rad=init,angle_deg=angle,zero_steps=zero,end_mm=end_mm,hold=verified,shown=show,images=pictures,
        key=a.get('key'),timing=read(t/'timing.json')if(t/'timing.json').exists()else None,scored=False)
    write(folder/'末端'/(tag+'.json'),record)
    print(tag,a['grade'],a['mechanical_observation'],len(motion),end_mm,zero,show,a['forces']['峰N'])
if __name__=='__main__':assert __debug__;measure(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
