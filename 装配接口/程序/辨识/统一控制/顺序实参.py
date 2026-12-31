"""Inspect commands actually loaded from tray starts, not the requested recipe."""
from pathlib import Path
import sys,math
from 比对实参 import canonical,read,write,sha,diff,report,EXTERNAL,CONTROL
def one(g,spec,source,u):
    t=g/'新策略/联试整程/整程'/u['tag'];tag=t.name;a=read(t/'input.json');settings=a['settings']
    assert a['policy']=='L' and a['sub']==4 and not any(a[k]for k in ['entry_only','pickup_only','branch','parent','from_grasp','reuse'])
    assert a['scene']==u['scene'] and a['scene']['rule']=='sweep'and a['scene']['condition']=='standard'
    assert a['scene']['mode']in ('earth_uniform_dress','earth_edge_dress','earth_local_dress')
    r=read(t.with_name(tag+'-meter')/'registration.json');f=spec['candidate'];reg=report/g.name/(tag+'_登记.json')
    assert read(reg)['registration']==sha(t.with_name(tag+'-meter')/'registration.json')
    assert r['study_lock']==sha(reg.parent/'统一登记.json')and r['from_tray']and not r['case_profile_used_for_motion']
    assert r['build']==f['build']and r['single_motion']==spec['common_toml']and r['external_profile']==u['toml']
    assert canonical(r['original_registration'])==u['registration']
    assert canonical(source)==f['source']and all(source[k]==b for k,b in a['source'].items())
    assert set(source)-set(a['source'])=={'model_provenance.json','preset.toml','release35.toml','requirements.txt','run.sh','settings.toml'}
    assert sha(t/'harness.json')==u['wire'] and settings['cell']==u['task']
    active={n:settings[n]for n in ['seek','turn']}
    assert canonical(active)==spec['expanded']
    H=a['source']
    packet=dict(name=tag,scene=u['case'],variant=g.name,input=sha(t/'input.json'),fresh=True,sub=a['sub'],program=f['source'],
        machine=canonical(H),assembly=H['finish/continuous.cpp'],guard=H['control/load_guard.hpp'],grade=H['finish/evaluate.py'],
        sensors=H['twin/sensor.py'],physical=H['finish/plant.hpp'],model=r['model'],controller=spec['expanded'],
        search=canonical(active['seek']),turn=canonical(active['turn']),actual={k:active[k.split('.')[0]][k.split('.')[1]]for k in sorted(CONTROL)},
        cell=settings['cell'],harness=sha(t/'harness.json'),handwire=sha(t/'wire_contact.json'),launch=sha(reg),extra=u['extra'])
    f0=t/'pickup/prefix.json'
    if f0.exists():
        s=read(f0);y=s['observations'];select=y.get('preload_choice')
        if select:packet['pickup']=dict(stage=s['status'],target=select['command_rad'],measured=select.get('measured_mm'),
            nominal=select['nominal_rad'],lead=y.get('plan_roll_deg'),heading=y.get('grasp_heading_deg',0.),
            raw=sha(t/'pickup/depth.npz'),pose=sha(t/'pickup/coordinates.npz'),sample=sha(f0))
    f0=t/'start/start.json'
    if f0.exists():
        s=read(f0);j=s['job'];route=s['log']['kinematic_trials'][-1];selected=route['selected'];path=route['ledger']
        arc=j['arc'];assert arc==u['task']['half_arc_deg']and j['budget']==u['task']['seconds']
        assert s['case']['axis_shift_deg']==selected
        assert j['cable_turn_deg']==u['task']['cable_turn_deg']
        assert path[0]['shift']==j['shift']==active['seek']['axis_shift_deg']and all(x['route_width']==arc for x in path)
        assert (arc==180. and 0.<=selected<=j['shift'])or selected==0.
        choice=next(x for x in path if x['shift']==selected and x['result']=='OK')
        assert choice['angular_need']<=j['cable_turn_deg']+1.e-7 and choice['minimum_margin']>=.5 and choice['checked']>0
        log=s['log']
        packet['route']=dict(initial=path[0]['shift'],selected=selected,first_screen=path[0]['result'],initial_cable_need=path[0]['angular_need'],
            width=2*arc,interval=[selected-arc,selected+arc],scan_cable_need=choice['angular_need'],elbow=choice['elbow'],path_checks=choice['checked'],
            preflight_margin=choice['minimum_margin'],actual_margin=log['actual_margin_deg'],command_twist=log['max_twist_deg'],
            actual_twist=log['twist_degrees'],measured_sweep=log['swept_deg'],packets=sha(t/'start/packets.npz'),
            pose=sha(t/'start/poses.npy'),stop=log['reason'],seconds=log['elapsed_s'],input_file=sha(f0),log=sha(t/'start/entry.csv'))
    f0=t/'finish/request.json'
    if f0.exists():
        req=read(f0);actions=req['actions'];turns=[x for x in actions if x[0]==6]
        assert canonical(actions)==spec['actions']and len(turns)==active['turn']['steps']and all(t[2]==active['turn']['span']for t in turns)
        assert req['model']==H['finish/socket.bin']and req['policy']=='L'and req['sub']==4
        assert [req['lib']]==[z for k,z in f['native'].items()if k.startswith('continuous-')]
        meas=req['corridor'].get('measurement',{})
        packet['plan']=dict(raw=sha(f0),actions=canonical(actions),n=len(actions),strokes=len(turns),span=turns[0][2],compiled=req['lib'],
             method=meas.get('method'),relative=meas.get('relative_deg'),sensor_input=canonical(req['corridor']))
    return packet
def collect(U,ver):
    home=U/ver;d=report/ver;f=d/'统一登记.json';spec=read(f)
    build=home/'新策略/联试整程/A/build.json';assert sha(build)==spec['candidate']['build']
    s=read(build)['source'];items=[];inputs={}
    folder=d/'装载实测'
    for u in spec['cases']:
        tag=u['tag'];t=home/'新策略/联试整程/整程'/tag
        if not(t/'input.json').is_file():continue
        y=read(t/'input.json');inputs[tag]=y['settings'];out=folder/(tag+'.json')
        if out.exists() and ('plan'in read(out)or not (t/'start/live.mjb').exists() and (t/'manifest.json').exists()):
            obj=read(out)
            assert obj['input']==sha(t/'input.json')and obj['program']==canonical(s)
        else:
            obj=one(home,spec,s,u)
            if 'plan'in obj or (t/'manifest.json').exists():write(out,obj)
        items.append(obj)
    if not items:return
    delta={k:diff(inputs[items[0]['name']],a) for k,a in inputs.items()}
    assert all(set(d)<=EXTERNAL for d in delta.values())
    for v in ['controller','machine','model','program','assembly','guard','grade','physical','harness','handwire','sensors']:
        assert len({t[v]for t in items})==1
    tables={t['plan']['actions']for t in items if 'plan'in t}
    assert len(tables)<=1
    data=dict(registration=sha(f),observer=sha(Path(__file__)),version=ver,data=items,profiles=1,same_control=True,plans=len(tables),
        complete_motion_logs=all('plan'in x for x in items),observed_delta=delta,compared_to=items[0]['name'],
        all_started=all(t['tag']in inputs for t in spec['cases']if not t['extra']),permitted_task_changes=sorted(EXTERNAL),no_result_assigned=True)
    for x in items:
        print(ver,x['name'],x['controller'][:14],(x.get('route')or{}).get('selected'),(x.get('plan')or{}).get('n'))
    write(d/'实参.json',data);return data
if __name__=='__main__':assert __debug__;collect(Path(sys.argv[1]).resolve(),sys.argv[2])
