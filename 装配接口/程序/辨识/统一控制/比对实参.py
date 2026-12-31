"""Compare observed inputs and issued commands. Works before the run ends.
The two schedules are not mixed. Receipts are never inferred from progress.
This module only consumes files already written by the simulator.
"""
import pathlib,hashlib,sys,json,csv,math,datetime
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parents[2];report=root/'验证/同版地面'
EXTERNAL={'cell.seconds','cell.half_arc_deg','cell.cable_turn_deg'}
CONTROL={'seek.axis_shift_deg','seek.close_preset','seek.close_limit','seek.redundancy_negative',
         'seek.redundancy_positive','turn.span','turn.steps'}
def digest(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return digest(json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def write(f,data):
    f.parent.mkdir(parents=True,exist_ok=True);q=f.with_suffix('.temp')
    q.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    if f.exists()and f.read_bytes()==q.read_bytes():q.unlink()
    else:q.replace(f)
def diff(a,b):
    assert set(a)==set(b)
    result={}
    for k in sorted(a):
        assert set(a[k])==set(b[k])
        for q in sorted(a[k]):
            if a[k][q]!=b[k][q]:result[k+'.'+q]=[a[k][q],b[k][q]]
    return result
def indicators(s):
    return {k:s[k]for k in ('seek','turn')}
def observe(g,u,ledger,version):
    folder=g/'新策略/联试整程';tag=u['tag'];p=folder/'整程'/tag;m=folder/'A/模型'
    f=p/'input.json';a=read(f)
    assert a['policy']=='L'and a['sub']==4 and not any(a[k]for k in ['reuse','branch','from_grasp','parent','entry_only','pickup_only'])
    assert a['scene']==u['scene'] and u['scene']['mode']=='earth_uniform_dress'
    assert a['scene']['condition']=='standard'and a['scene']['rule']=='sweep'
    src=read(m.parent/'build.json')
    lock=ledger['v8'if version=='V8'else 'v7']
    assert sha(m.parent/'build.json')==lock['build']and canonical(src['source'])==lock['source']
    assert all(src['source'][k]==h for k,h in a['source'].items())
    assert all(sha(m/k)==h for k,h in lock['components'].items())
    registration=read(p.with_name(tag+'-meter')/'registration.json')
    assert u['registration']==canonical(registration['original_registration']) and registration['build']==lock['build']
    assert sha(p/'harness.json')==u['wire']
    limits=a['settings']['cell'];active=indicators(a['settings'])
    if version=='V8':
        assert limits==u['task'] and canonical(active)==ledger['expanded']
        assert registration['single_motion']==ledger['common_toml']
    else:assert canonical(a['settings'])==u['conditions']
    info=dict(name=tag,scene=u['case'],variant=version,input=sha(f),machine=canonical(a['source']),program=lock['source'],
        assembly=a['source']['finish/continuous.cpp'],guard=a['source']['control/load_guard.hpp'],grade=a['source']['finish/evaluate.py'],
        sensors=a['source']['twin/sensor.py'],physical=a['source']['finish/plant.hpp'],model=registration['model'],
        controller=canonical(active),search=canonical(active['seek']),turn=canonical(active['turn']),
        actual={k:active[k.split('.')[0]][k.split('.')[1]]for k in sorted(CONTROL)},
        cell=limits,harness=sha(p/'harness.json'),handwire=sha(p/'wire_contact.json'),fresh=True,sub=a['sub'],
        staged_names=sorted(k for k in src['source']if k not in a['source']),controller_profile=sha(p.with_name(tag+'-meter')/'registration.json'))
    ready=p/'pickup/prefix.json'
    if ready.exists():
        state=read(ready);scan=state['observations'];choice=scan.get('preload_choice',{})
        if choice:
            info['pickup']=dict(stage=state['status'],target=choice['command_rad'],measured=choice.get('measured_mm'),nominal=choice['nominal_rad'],
               lead=scan.get('plan_roll_deg'),heading=scan.get('grasp_heading_deg',0.),raw=sha(p/'pickup/depth.npz'),
               pose=sha(p/'pickup/coordinates.npz'),sample=sha(ready))
    picked=p/'start/start.json'
    if picked.exists():
        a0=read(picked);job=a0['job'];route=a0['log']['kinematic_trials'][-1]
        path=route['ledger'];selected=route['selected'];arc=job['arc']
        assert math.isclose(arc,limits['half_arc_deg'])and job['cable_turn_deg']==limits['cable_turn_deg']and job['budget']==limits['seconds']
        assert path[0]['shift']==job['shift']==active['seek']['axis_shift_deg']
        assert all(x['route_width']==arc for x in path)
        assert a0['case']['axis_shift_deg']==selected
        assert selected==0. if arc<180. else 0.<=selected<=job['shift']
        candidate=next(x for x in path if x['shift']==selected and x['result']=='OK')
        assert candidate['minimum_margin']>=.5 and candidate['angular_need']<=limits['cable_turn_deg']+1e-8 and candidate['checked']>0
        info['route']=dict(initial=path[0]['shift'],selected=selected,first_screen=path[0]['result'],initial_cable_need=path[0]['angular_need'],
            width=2*arc,interval=[selected-arc,selected+arc],scan_cable_need=candidate['angular_need'],elbow=candidate['elbow'],path_checks=candidate['checked'],
            preflight_margin=candidate['minimum_margin'],actual_margin=a0['log']['actual_margin_deg'],command_twist=a0['log']['max_twist_deg'],
            actual_twist=a0['log']['twist_degrees'],measured_sweep=a0['log']['swept_deg'],
            packets=sha(p/'start/packets.npz'),pose=sha(p/'start/poses.npy'),stop=a0['log']['reason'],seconds=a0['log']['elapsed_s'],
            input_file=sha(picked),log=sha(p/'start/entry.csv'))
    k=p/'finish/request.json'
    if k.exists():
        request=read(k);motions=request['actions'];strokes=[x for x in motions if x[0]==6]
        assert len(strokes)==active['turn']['steps'] and all(x[2]==active['turn']['span']for x in strokes)
        assert request['sub']==4 and request['policy']=='L'and request['model']==src['source']['finish/socket.bin']
        assert request['lib']in {x for n,x in lock['native'].items()if n.startswith('continuous-')}
        b=request['corridor']['measurement']
        info['plan']=dict(raw=sha(k),actions=canonical(motions),n=len(motions),strokes=len(strokes),span=strokes[0][2],compiled=request['lib'],
             method=b.get('method'),relative=b.get('relative_deg'),sensor_input=canonical(request['corridor']))
    return a['settings'],info
def collect(U,version):
    home=U/version;out=report/version;plan=out/'统一登记.json';frozen=read(plan)
    setting={};items=[]
    for x in frozen['cases']:
        target=home/'新策略/联试整程/整程'/x['tag']
        if not(target/'input.json').exists():continue
        cfg,t=observe(home,x,frozen,version);setting[t['name']]=cfg;items.append(t)
    if not items:return
    rows={x['name']:diff(setting[items[0]['name']],setting[x['name']]) for x in items}
    assert all(set(x)<=EXTERNAL.union(CONTROL) for x in rows.values())
    if version=='V8':assert all(set(x)<=EXTERNAL for x in rows.values())
    assert all(len({r[v]for r in items})==1 for v in ['program','machine','guard','assembly','sensors','grade','physical','model','harness','handwire'])
    sections={r['controller']:indicators(setting[r['name']])for r in items}
    unique={r['plan']['actions'] for r in items if 'plan'in r}
    if version=='V8':assert len(sections)==1 and len(unique)<=1
    data=dict(observer=sha(Path(__file__)),registration=sha(plan),version=version,data=items,permitted_task_changes=sorted(EXTERNAL),
               all_started=len(items)==len(frozen['cases']),profiles=len(sections),plans=len(unique),same_control=len(sections)==1,
               complete_motion_logs=all('plan'in x for x in items),compared_to=items[0]['name'],observed_delta=rows,
               no_result_assigned=True)
    write(out/'实参.json',data)
    for sig,cfg in sections.items():
        assert canonical(cfg)==sig;write(out/'动作参数'/(sig+'.json'),cfg)
    print(version,len(items),'profiles',len(sections),'action tables',len(unique))
    for row in items:print(row['name'],row['controller'][:12],row.get('route',{}).get('selected'),row.get('plan',{}).get('n'))
if __name__=='__main__':
    assert __debug__
    for label in sys.argv[2:]or ['V7','V8']:collect(Path(sys.argv[1]).resolve(),label)
