"""Generate a tray-starting controller from the previously frozen candidate.
There is no prior state restoration or checkpoint horizon in this version.
Inputs, physical kernels, sensors and native evaluator are checked separately.
"""
from pathlib import Path
import sys,os,datetime,shutil,json,subprocess as sp
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent),str(here.parent/'并行')]
from 整程 import sha,read,base,setup,write
from 实手整程 import validate
from 实手核验 import validate_trial
from 重新取证 import control as reacquire,camera
from 低载复证 import enable,control as late
from 保持夹持 import common,steady
from 牵引分配 import radial,prepare
from 两帧法向 import dual
from 几何 import once
CPP='finish/continuous.cpp';GUARD='control/load_guard.hpp';CAM='finish/光学接口.py';RULE='finish/双侧余隙.py';OBS='twin/proof.py'
def whole(code):
    # The repeated command table need only be allocated once. Reassigning
    # a vector from a range of its own iterators is not supported.
    code=prepare(steady(late(reacquire(code))))
    code=once(code,'                scheduled.assign(table,table+count*COL);',
                   '                if(scheduled.empty())scheduled.assign(table,table+count*COL);')
    # A negative, contradictory, or unknown image does not count toward
    # a new earlier witness. Absence of a requested frame is exceptional.
    code=once(code,'previous_work=complete && !ok && release.station==shoulder?',
                   'previous_work=complete && !ok && views!=0 && release.station==shoulder?')
    code=once(code,'}else if(ok && verification<0 && !opposite){',
                   '}else if(ok && verification<0 && !opposite && views!=0){')
    code=once(code,'if(at && mark.high && mark.bearing && mark.chosen==26.6)shoulder=at;',
                   'if(at && table[at*COL]==6. && mark.high && mark.bearing && mark.chosen==26.6)shoulder=at;')
    assert 'if(j==at+51)' not in code and 'if(at>0 && !torqued' not in code
    return code
def files(d,ref):
    pilot=d/'牵引分配/A/模型';g=pilot/GUARD
    assert sha(g)==read(pilot.parent/'build.json')['source'][GUARD]
    intended=radial(common(enable((d/'终检版/对槽同姿/carry/模型'/GUARD).read_text())))
    assert intended==g.read_text()
    return {GUARD:intended,CPP:whole((ref/CPP).read_text()),CAM:camera((ref/CAM).read_text()),
            RULE:(here/'双侧余隙.py').read_text(),OBS:dual((ref/OBS).read_text())}
def build(d,m,ref,store):
    parent=read(ref.parent/'build.json');assert all(sha(ref/k)==h for k,h in parent['source'].items())
    proposed=files(d,ref)
    if not m.exists():
        shutil.copytree(ref,m,ignore=shutil.ignore_patterns('bin','__pycache__','*.pyc'))
        for k,s in proposed.items():
            f=m/k;f.write_text(s);parent['changes'][k]=parent['source'][k]=sha(f)
        parent.update(full_reacquire=sha(Path(__file__)),same_verified_load=sha(d/'牵引分配/A/build.json'),
            parent_active=sha(ref.parent/'build.json'),dual_normal=sha(here/'两帧法向.py'),gap_rule=sha(here/'双侧余隙.py'),
            dependency={x:sha(here/x)for x in ['重新取证.py','低载复证.py','保持夹持.py','牵引分配.py','两帧法向.py','双侧余隙.py']})
        write(m.parent/'build.json',parent)
    doc=read(m.parent/'build.json');old=read(ref.parent/'build.json')
    assert doc['full_reacquire']==sha(Path(__file__)) and doc['parent_active']==sha(ref.parent/'build.json')
    assert all(sha(here/k)==val for k,val in doc['dependency'].items())
    assert all(sha(m/k)==h for k,h in doc['source'].items())
    assert not set(old['source'])-set(doc['source'])
    assert {k for k,h in doc['source'].items()if old['source'].get(k)!=h}==set(proposed)
    assert all((m/k).read_text()==t for k,t in proposed.items())
    for k in ('finish/evaluate.py','inspection.py','finish/plant.hpp','finish/insert_load.hpp','physics/coupling.hpp','physics/mate_tables.hpp','finish/socket.bin',
              'twin/sensor.py','challenge/study.py','twin/dynamics.py','physics/kit.hpp','physics/rod.hpp','data/surfaces.npz','control/seek.hpp'):
        assert sha(ref/k)==sha(m/k),k
    return doc
def launch(L,z,tag):
    d=z/'新策略';v,no=tag.split('_L');assert v=='A'
    e=d/'联试整程';src=d/'定心整程'/v/'模型';old=z/'构建'/v/'模型';m=e/v/'模型'
    out=here.parents[2]/'验证/换抓';store=out/'联试验证';store.mkdir(exist_ok=True,parents=True)
    doc=setup(L,old,v,no);assert doc['lab']=='地面'
    baseline=L/'辨识/运行'/doc['lab']/doc['quality']/doc['case']
    transfer=read(out/'余隙/牵引复核.json')
    assert transfer['record']['mechanical'] and transfer['through']==19443
    assert transfer['record']['held']['observation'] and read(out/'余隙/唇口记忆.json')['intervention_to_253']['top']<15.0114
    assert read(out/'余隙/前序一致.json')['steps']==75899
    root=e/'整程';folder=root/tag;meter=root/(tag+'-meter')
    validate(old,d/'静置整程/A/模型',folder,baseline)
    if folder.exists()or meter.exists():raise FileExistsError(folder)
    if shutil.disk_usage(d).free<314*2**30:raise OSError('300 GiB floor')
    spec=build(d,m,src,store)
    meter.mkdir(parents=True);(meter/'camera').mkdir()
    note=dict(case=tag,original_registration=doc,model=sha(m/'model_provenance.json'),changes=spec['changes'],
         build=sha(m.parent/'build.json'),controller=sha(m/CPP),evaluator=sha(m/'finish/evaluate.py'),handoff_camera=sha(m/CAM),
         work=sha(Path(__file__)),study='regrasp',part_of_registered_L_score=False)
    write(meter/'registration.json',note)
    registration=dict(case=doc['case'],tag=tag,from_tray=True,parent=sha(src.parent/'build.json'),build=note['build'],
           previous_physical=sha(out/'余隙/牵引复核.json'),marked=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           control=note['controller'],force=sha(m/GUARD),camera=sha(m/OBS),veto=sha(m/RULE),program=note['work'],
           model=note['model'],evaluator=note['evaluator'],source_deltas=sorted(files(d,src)),same_trial_states_used=False,
           title='fresh development check. Report original grade, separate sustained mechanical observation and peaks, including any new failure.')
    write(store/(tag+'_登记.json'),registration)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',J35_LOG=str(meter),
        J35_BEARING_LOG=str(meter/'bearing.f64'),J35_CAMERA_LOG=str(meter/'camera'),J35_REPLAY_DISPLAY=str(base.parent/'交付件/校正双环境/回放数据'))
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J35_COMPARE_MOTOR','J35_REPLAY_END','F_ORBIT_LEDGER','J35_LESS_SUPPORT','J35_SINGLE_TEST'):env.pop(k,None)
    with folder.with_suffix('.log').open('x')as log:
        job=[sys.executable,'-Bu',L/'工具/单次.py',doc['case'],'--condition',doc['quality'],'--src',m,'--out',folder]
        print('fresh',tag,doc['lab'],doc['quality'],doc['case'],note['build'][:14],flush=True)
        sp.run(job,env=env,stdout=log,stderr=sp.STDOUT,cwd=L,check=True)
    check=validate_trial(L,old,m,folder,baseline)
    print('independent hand arrays',len(check['matched_arrays']))
if __name__=='__main__':assert __debug__;launch(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
