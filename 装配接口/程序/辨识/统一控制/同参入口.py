"""One movement configuration for every ground input. The task supplies
the requested search interval, cable travel budget and time horizon. The
case name / seed is passed to the simulator, not to the policy factory.
The controller, safety and numerical protocols are frozen before launch.
"""
import os,sys,hashlib,json,tomllib,math,shutil,subprocess as sp,datetime
from pathlib import Path
here=Path(__file__).resolve().parent;ad=here.parents[2]
from 封版 import TAGS,read,write,sha,hashes,setup,canonical
MODIFIED=('run.py','challenge/study.py')
EXTERNAL=('half_arc_deg','cable_turn_deg','seconds')
def once(text,needle,new):
    assert text.count(needle)==1,needle
    return text.replace(needle,new)
def planner(src):
    # Preserve the requested search interval instead of truncating its
    # negative side to pay for a preferred origin. Infeasibility is a
    # preflight result: the physical and kinematic checks stay in place.
    r=(src/'run.py').read_text()
    r=once(r,"    available=max(0., cell['cable_turn_deg']-abs(planned_roll)-1.-shift)","""    # The route screen checks both ends and the prior line rotation.
    # A partial arc describes specific directions, not a free width.""")
    r=once(r,'arc=min(cell["half_arc_deg"], available),','arc=cell["half_arc_deg"],')
    s=(src/'challenge/study.py').read_text()
    s=once(s,"\n    order=(t.elbow.copy(),t.path_checks.copy())","""\n    # A partial sweep cannot be translated without losing directions.
    # Keep the original trial in the ledger, then screen the neutral path.
    # For full coverage only, different origins cover the same directions.
    if item['shift']>0. and (item['arc']<180. or initial['result']!='OK'):
        candidate=fixed_route(t,E,meta,dict(item,shift=0.),command)
        plan.append(dict(shift=0.,elbow=t.elbow.copy(),**candidate))
        return 0.,candidate,plan
    order=(t.elbow.copy(),t.path_checks.copy())""")
    return {MODIFIED[0]:r,MODIFIED[1]:s}
def common(movement,cell):
    """No scene number, commanded motion, pose or previous result input."""
    assert set(cell)==set(EXTERNAL)|{'ring_grip_mu','finger_cap_nm'}
    assert cell['ring_grip_mu']==.45 and cell['finger_cap_nm']==4.
    s='[cell]\n'+''.join(f'{k} = {cell[k]}\n'for k in sorted(cell))+'\n'+movement
    cfg=tomllib.loads(s)
    assert cfg['cell']==cell
    assert set(cfg)=={'cell','seek','turn'}
    return s
def dirs(z):
    d=z/'新策略';g=d/'同版地面/V8'
    return d,g,g/'新策略/联试整程',ad/'验证/同版地面/V8'
def make(L,z):
    d,g,e,out=dirs(z)
    src=d/'联试整程/A/模型';m=e/'A/模型';out.mkdir(parents=True,exist_ok=True)
    (e/'整程').mkdir(exist_ok=True,parents=True);(g/'输入').mkdir(exist_ok=True,parents=True)
    previous=out.parent/'V7/统一登记.json';locked=read(previous)
    assert locked['v7']==hashes(src)
    proposal=planner(src)
    if not m.exists():
        assert shutil.disk_usage(g).free>312*2**30
        shutil.copytree(src,m,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.log','*.pending'))
        b=read(src.parent/'build.json')
        for k,text in proposal.items():
            (m/k).write_text(text);b['changes'][k]=b['source'][k]=sha(m/k)
        b.update(common_entry=sha(Path(__file__)),common_parent=sha(src.parent/'build.json'))
        write(m.parent/'build.json',b)
    current=read(m.parent/'build.json');ref=read(src.parent/'build.json')
    assert current['common_entry']==sha(Path(__file__))
    assert current['common_parent']==sha(src.parent/'build.json')
    assert all((m/k).read_text()==s for k,s in proposal.items())
    assert set(ref['source'])==set(current['source'])
    assert {k for k,v in current['source'].items()if ref['source'][k]!=v}==set(MODIFIED)
    before=hashes(m)
    assert all(before[k]==locked['v7'][k]for k in ('components','native'))
    # Freeze the entire seek and turn sections verbatim, independently of
    # which profile originally named the task. Only [cell] comes from the task.
    profile=L/'条件/原条件/preset.toml'
    common_text='[seek]'+profile.read_text().split('[seek]',1)[1]
    frozen=g/'输入/控制.toml'
    if not frozen.exists():frozen.write_text(common_text)
    assert frozen.read_text()==common_text
    reference=read(d/'联试整程/整程/A_L09/input.json')['settings']
    rows=[]
    for x in locked['cases']:
        key=x['case'];tag=x['tag'];spec=setup(L,z/'构建/A/模型','A',tag[-2:])
        assert x['registration']==canonical(spec)
        b=L/'辨识/运行'/spec['lab']/spec['quality']/key
        assert sha(b/'input.json')==x['profile']
        original=read(b/'input.json');cell=original['settings']['cell']
        text=common(common_text,cell)
        location=g/'输入'/(canonical(cell)+'.toml')
        if not location.is_file():location.write_text(text)
        assert location.read_text()==text
        rows.append(dict(x,task=cell,toml=sha(location),toml_cell_key=canonical(cell)))
    # Every candidate has the same actual expanded numerical vector. Check
    # the full expansion again when the simulator produces input.json.
    settings={k:reference[k]for k in ('seek','turn')}
    sig=dict(version='V8',parent=sha(previous),launcher=sha(Path(__file__)),source_profile=sha(profile),
      common_toml=sha(frozen),external_fields=list(EXTERNAL),v8=before,expanded=canonical(settings),
      parameters={k:{n:settings[k][n] for n in fields}for k,fields in {
       'seek':['axis_shift_deg','close_limit','close_preset','redundancy_negative','redundancy_positive'],
       'turn':['span','steps']}.items()},changes=list(MODIFIED),cases=rows,
      basis='pre-existing V7 long-arc motion and grasp controls, unchanged for all three original ground scenes',
      use='from tray. No states, images, pose, or target orientation inherited. Clock, grade and raw failures retained.',
      criterion='validate complete mechanical path and 60 s stability separately from the original 128-pair score',
      registered=datetime.datetime.now(datetime.timezone.utc).isoformat())
    plan=out/'统一登记.json'
    if plan.exists():assert read(plan)==dict(sig,registered=read(plan)['registered'])
    else:
        assert not any((e/'整程'/t).exists()for t in TAGS);write(plan,sig)
    print('frozen',sig['v8']['source'],sig['expanded'],sig['parameters'],flush=True)
def start(L,z,tag):
    d,g,e,out=dirs(z);path=out/'统一登记.json';s=read(path);m=e/'A/模型'
    assert tag in TAGS and hashes(m)==s['v8'] and s['launcher']==sha(Path(__file__))
    row=next(r for r in s['cases']if r['tag']==tag)
    doc=setup(L,z/'构建/A/模型','A',tag[-2:])
    assert canonical(doc)==row['registration']and doc['lab']=='地面'and doc['quality']=='原条件'
    baseline=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
    inp=read(baseline/'input.json');cell=inp['settings']['cell'];motion=g/'输入/控制.toml'
    preset=g/'输入'/(canonical(cell)+'.toml')
    assert sha(motion)==s['common_toml'] and sha(preset)==row['toml']and preset.read_text()==common(motion.read_text(),cell)
    assert sha(baseline/'input.json')==row['profile'] and row['scene']==inp['scene']
    condition=inp['scene']['condition']
    assert condition=='standard' and inp['scene']['mode']=='earth_uniform_dress' and inp['sub']==4
    case=read(L/'baseline.json')['cases'][doc['case']]
    assert case['id']==inp['scene']['id']and case['supply']=='uniform'
    folder=e/'整程'/tag;meter=e/'整程'/(tag+'-meter')
    assert not folder.exists() and not meter.exists()
    assert shutil.disk_usage(g).free>311*2**30
    meter.mkdir();(meter/'camera').mkdir()
    spec=read(m.parent/'build.json')
    note=dict(case=tag,original_registration=doc,model=sha(m/'model_provenance.json'),changes=spec['changes'],
        build=sha(m.parent/'build.json'),controller=sha(m/'finish/continuous.cpp'),evaluator=sha(m/'finish/evaluate.py'),
        handoff_camera=sha(m/'finish/光学接口.py'),work=sha(Path(__file__)),study='common_controller',part_of_registered_L_score=False,
        study_lock=sha(path),single_motion=sha(motion),external_task=cell,external_profile=sha(preset),expanded=s['expanded'],
        case_profile_used_for_motion=False,from_tray=True)
    write(meter/'registration.json',note)
    write(out/(tag+'_登记.json'),dict(tag=tag,case=doc['case'],from_tray=True,stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        registration=sha(meter/'registration.json'),build=note['build'],profile=sha(preset),motion=sha(motion),task=cell,lock=sha(path)))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
      PYTHONDONTWRITEBYTECODE='1',J35_LOG=str(meter),J35_BEARING_LOG=str(meter/'bearing.f64'),
      J35_CAMERA_LOG=str(meter/'camera'),J35_REPLAY_DISPLAY=str(ad.parent/'交付件/校正双环境/回放数据'))
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT','J35_SINGLE_TEST'):
        env.pop(k,None)
    # Same simulation CLI as the L launcher. Only the scene factory uses
    # the requested specimen identifier. Raw input.json is checked afterwards.
    call=[sys.executable,'-Bu',m/'main.py','--policy','L','--condition',condition,'--settings',preset,
          '--id',str(case['id']),'--supply',case['supply'],'--sub','4','--out',folder,'--layout','assist','--cores','32']
    print('launch',tag,doc['case'],sha(motion),flush=True)
    with folder.with_suffix('.log').open('x')as f:
        sp.run(call,env=env,cwd=m,stdout=f,stderr=sp.STDOUT,check=True)
    b=read(folder/'input.json')
    assert not any(b[k]for k in ['reuse','branch','from_grasp','parent','entry_only','pickup_only'])
    assert b['settings']['cell']==cell and canonical({k:b['settings'][k]for k in ('seek','turn')})==s['expanded']
    assert b['scene']==inp['scene']
    assert set(spec['source'])-set(b['source'])=={'model_provenance.json','preset.toml','release35.toml','requirements.txt','run.sh','settings.toml'}
    assert all(spec['source'][n]==digest for n,digest in b['source'].items())
    assert hashes(m)==s['v8']
if __name__=='__main__':
    assert __debug__
    L,z=map(lambda x:Path(x).resolve(),sys.argv[1:3])
    if sys.argv[3]=='lock':make(L,z)
    else:start(L,z,sys.argv[3])
