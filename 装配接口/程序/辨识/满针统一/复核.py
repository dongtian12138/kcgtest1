"""Same estimator and physical evaluator for both environments.
Report native rejection rather than reconstruct a successful verdict."""
from 公用 import *
from 台位 import item
from 展开核查 import checkrun
from 进度 import lines,raw
from 载荷 import blocks
from 受力全窗 import records
from 实手核验 import surface
from 单次做功 import observer
from 末段判读 import receipt
from 运动测矩 import inputs,restored
from 名义可用传矩 import nominal
import numpy as np
def independent(root,readout):
    # Use the version-specific fixture reference in the independent reader.
    y=observer()
    y.__globals__['OUT']=root
    return y
def witness(v,p,post):
    q=post/'控制标尺.json'
    reference=read(O/v/'定版.json')['reference']
    assert reference==ref(v)
    work=D/v/'检具标尺'
    f=work/'标尺.json'
    if not f.exists():write(f,dict(reference_Nm=reference,bench=sha(benchmark(v))))
    assert read(f)['reference_Nm']==reference
    rec=p/'finish';table=lambda n:lines(rec/('trajectory.csv.'+n))
    led={k:table(k)for k in ('qualification','regrasp','reserve','preload','gap','events','forces','departure','lock')}
    trace=independent(work,q)(rec,p/'manifest.json','trajectory.csv')
    true=receipt(led,trace)
    assert trace['reference']==sha(f)
    wave=raw(rec/'trajectory.csv.guard',78)
    sense=raw(rec/'trajectory.csv.sensing',14);ticks=raw(rec/'trajectory.csv.ticks',29)
    assert np.array_equal(wave[:,:2],sense[:,:2])and np.all(np.diff(sense[:,0])==32)
    direct=inputs(ticks,sense)
    frames=raw(rec/'m2_steps.f64',18)
    assert len(wave)==len(frames)//32
    attach={int(x['turn']):x for x in led['preload']}
    report=[]
    for w in trace['data']:
        j=w['turn'];m=next(k for k in led['lock']if int(k['index'])==j);band=float(attach[j]['bridge_band_Nm'])
        points=wave[(wave[:,1]==j)|(wave[:,1]==j+1)][-24:,16:19]
        capacity=nominal(points.mean(axis=0),band)
        limit=reference+3.*math.sqrt(2.)*float(m['sigma_Nm'])
        b=next(k for k in led['qualification']if int(k['turn'])==j)
        assert abs(w['torque_ref']-limit)<1.e-8
        assert abs(float(b['balanced_capacity'])-capacity)<1.e-7
        valid=(min(w['thread_N'],w['stop_N'])>0. and w['hand_steps']==0)
        reason=dict(turn=j,available=capacity,threshold=limit,observed=max(w['measured_peaks']),work=w['work_J'],
               required=w['min_work_J'],raw_approval=w['actual_permit'],check_passed=w['proposed_before_camera'],
               supported=bool(valid),visual=w['actual_views'],opening=w['opening'])
        report.append(reason)
    q=post/'控制标尺.json'
    alarms=[dict(step=int(row['step']),action=int(row['index']),cause=int(row['event']))for row in led['events']]
    assert len([a for a in alarms if a['cause']>0])==int((wave[:,71]>0).sum())
    assert len([a for a in alarms if a['cause']<0])==int((wave[:,71]<0).sum())
    photos=[];meter=p.with_name(p.name+'-meter')
    vis=meter/'camera/optics.jsonl'
    if vis.exists():
        for x in vis.read_text().splitlines():
            a=json.loads(x)
            photos.append(dict(open=a['read'],compatible=bool(a['compatible'])))
    fields=trace['data']
    if true['permitted']:
        j=true['permitted']['turn']
        r,=[a for a in fields if a['actual_permit']]
        assert j==r['turn'] and r['actual_views']==1 and r['proposed_before_camera']
        assert any(b['open']==r['opening']and b['compatible']for b in photos)
        assert not next(x['alarm']for x in true['entries']if x['permitted'])
    out=dict(plan=true,check=report,diagnosis=trace,calibration=read(f),encoder_packets=len(wave),
             alerts=alarms,camera=photos,action_evidence=sha(rec/'trajectory.csv.regrasp'),
             overguard=sum(x['cause']>0 for x in alarms),release=true['permitted'],independent=True,scored=False)
    write(q,out)
    return out

def audit(v,t):
    p,m,o=paths(v,t);b=cmodel(v);x=checkrun(v,t,True)
    source=read(p/'manifest.json')
    r=read(p/'result.json');state=r['outcome']
    assert sha(p/'result.json')==source['result.json']
    record=m/'原生.txt';assert record.exists() and record.read_text().splitlines()[-1].strip()==state
    check=read(m/'summary.json')
    assert check['outcome']==state and check['evidence_sha']==sha(p/'result.json')
    phys=surface(L,published(v),b,p,item(t)[3])
    assert (p/'orbit.json').exists()==(x['lab']=='轨道')
    if x['lab']=='轨道':assert read(p/'orbit.json')==read(item(t)[3]/'orbit.json')
    h=read(p/'input.json')['source']
    config=spec(v);coupling='physics/coupling.hpp'
    assert h[coupling]==sha(b/coupling)==config['assembly'][coupling]
    if config.get('pressure_solver'):
        from 压力版本 import verified_text,check as check_numeric
        assert check_numeric(config)=='balance_after_limit'
        assert (b/coupling).read_text()==verified_text((published(v)/coupling).read_text())
    else:assert h[coupling]==sha(published(v)/coupling)
    for key in ('main.py','finish/plant.hpp','finish/insert_load.hpp','data/grasp.xml',
                'physics/rod.hpp','physics/orbit.hpp','finish/evaluate.py','inspection.py'):
        assert h[key]==sha(published(v)/key)
    common=dict(scoring=sha(b/'finish/evaluate.py'),app=sha(b/'main.py'),code=sha(Path(__file__)),
                original_result=sha(p/'result.json'),outcome=state,native_rc=0,manifest=sha(p/'manifest.json'),
                official_report=sha(record),surface=phys,inputs=sha(o/'实际装载.json'),program=x['program'])
    write(m/'checked.json',common)
    write(o/'原生复核.json',common)
    if not (p/'finish/trajectory.csv.forces').exists():
        print('no final drive',state);return
    pol=witness(v,p,o)
    a=records(p,m,p/'finish','trajectory.csv',True)
    a.update(case=t,program=x['program'],manifest=common['manifest'],meter=sha(m/'summary.json'))
    write(o/'指力.json',a)
    f=p/'finish';ledger=lines(f/'trajectory.csv.forces')
    force=raw(m/'2.f64',22);mechanical=raw(f/'m2_steps.f64',18)
    assert len(mechanical)==len(force)==a['late_steps']
    hardware=raw(p/'digits.f32',24,4)
    assert a['actual_steps']==len(hardware)
    values=hardware[:,3:6][:,::-1]
    req=read(f/'request.json')
    stage={};offset=0;opened=[];first_contact=None
    for k in ledger:
        i=int(k['index']);count=int(k['steps'])
        if i<0:continue
        assert i not in stage
        stage[i]=(offset,offset+count)
        section=mechanical[offset:offset+count];off=force[offset:offset+count]
        if first_contact is None and np.any(section[:,10]>0):
            first_contact=dict(index=i,step=offset+int(np.argmax(section[:,10]>0)))
        assert count==len(section)
        offset+=count
    assert offset==len(force)
    for pair in pol['plan']['entries']:
        i=pair['open'];u,z=stage[i];s=mechanical[u:z];g=force[u:z]
        idle=(g[:,[16,10,4,21,15,9]]==0.).all(1)
        supported=(s[:,9]>0)&(s[:,10]>0)&(s[:,13]==128.)&(s[:,14]>0)&idle
        opened.append(dict(turn=pair['turn'],open=i,permit=pair['permitted'],verified=bool(supported.all()),
              total=len(s),retained=int(supported.sum()),hand_steps=int((~idle).sum()),thread_min_N=float(s[:,9].min()),
              shoulder_min_N=float(s[:,10].min()),active_min=int(s[:,13].min()),seal_min_N=float(s[:,14].min())))
    stop=read(f/'end.json');checks=r.get('checks',{})
    basic=state=='SEATED_AND_LOADED'
    native=dict(first_seat=first_contact,original=state,steps=a['actual_steps'],trial=t,version=v,pairs=128,
       registered=sha(o/'登记.json'),proof=sha(o/'控制标尺.json'),input=sha(o/'实际装载.json'),record=sha(p/'result.json'),
       outcome=basic,force_record=sha(o/'指力.json'),peak=a['peak_N'],
       peak100=[q['windows']['100']['N']for q in a['all']],max_drive_abs=np.max(np.abs(values),axis=0).tolist(),
       over30_ms=[w['above30_ms']for w in a['all']],alarms=pol['overguard'],openings=opened,
       controller=sha(b/'finish/continuous.cpp'),evaluator=sha(b/'finish/evaluate.py'),checks=checks,
       fixture_count=int((p/'digits.f32.fixture').stat().st_size//(18*8)),
       wire_entries=int((p/'cable_hand.f64').stat().st_size//(40*8)),reason=r.get('reason',None),
       stage_stop=stop['result'],end_depth_mm=float(mechanical[-1,16]),end_seat_N=float(mechanical[-1,10]),
       end_pairs=int(mechanical[-1,13]),max_pairs=int(mechanical[:,13].max()),wire=sha(p/'harness.json'),
       steps_7680=len(force),environment=x['lab'],num_rotations=sum(int(k['act'])==6 for k in ledger),program=sha(Path(__file__)))
    if basic:
        assert all(checks.values())and r['seat_force_all_hold'] and r['hold']['steps']==23040
        assert pol['release']and len(opened)and opened[-1]['permit']
        assert lines(f/'trajectory.csv.departure')[-1]['observed']=='CLEAR'
        tail=mechanical[-23040:]
        assert len(tail)==23040
        mask=(tail[:,9]>0)&(tail[:,10]>0)&(tail[:,13]==128.)&(tail[:,14]>0)&(tail[:,11]==0)&(tail[:,12]==0)
        ok=not np.any(force[-23040:,[16,10,4,21,15,9]])
        geo=read(p/'clearance.json')
        native.update(geometry=geo,retained3=int(mask.sum()),hold_hand_free=ok,hold=r['hold'],release=r['release_trace'],
           angle_deg=r['net_nut_deg'],sim_s=r['simulated_s'],handoff=r['handoff_mm'],bypass=r['contact_history']['bypass_attempts'])
        assert geo['min_gap_mm']>0. and geo['cable_reserve_mm']>0. and geo['robot_pair_events']==0
    native['short_verified']=bool(basic and native['retained3']==23040 and native['hold_hand_free']and opened[-1]['verified'])
    write(o/'整程.json',native)
    print(t,state,'max',np.round(a['peak_N'],2),'pin',native['end_pairs'],'held',native.get('retained3'),native['short_verified'])
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:3])
