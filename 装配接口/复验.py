"""Construct a fresh, checked ground simulation from the packaged inputs.
The archived receipts are for the historical M2 baseline only. Every new
controller trial starts at the tray. This program never communicates with hardware.
"""
import argparse,hashlib,json,os,pathlib,shutil,subprocess as sp,sys,zipfile
from pathlib import Path
home=Path(__file__).resolve().parent
inputs=home/'复验'
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def materialize(out):
    metadata=read(inputs/'输入来源.json');f=inputs/'基线4输入.zip'
    require(sha(f)==metadata['digest']=='c156dd0c77c9304d15ef0117cc992e8b32af0873b173c54e1921f5a62478399e','baseline archive checksum')
    require(len(metadata['entries'])==152,'archive size')
    out.mkdir(exist_ok=False)
    with zipfile.ZipFile(f)as src:
        require(len(src.namelist())==152 and set(src.namelist())==set(metadata['entries']),'baseline file list')
        for key,h in metadata['entries'].items():
            p=out/key
            require(p.resolve().is_relative_to(out.resolve()) and not p.exists() and not p.is_symlink(),key)
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('xb')as dst,src.open(key)as file:shutil.copyfileobj(file,dst)
            require(sha(p)==h,key)
    for line in (out/'assembly/sources.sha256').read_text().splitlines():
        h,k=line.split('  ',1)
        require(h==metadata['entries']['assembly/'+k],k)
    return metadata['digest']
def cli():
    if not __debug__:raise SystemExit('Use Python without -O. Mechanical checks require assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path,help='new directory outside the released model files')
    p.add_argument('--model',choices=['A','B','C','TE'],default='C')
    p.add_argument('--action',choices=['build','geometry','cycle','transmission','ground','separation'],default='geometry')
    p.add_argument('--case',choices=['1693_uniform','1864_uniform','1867_uniform_preset','2034_edge','2037_local','2042_edge','2042_local','2043_local'],default='2042_local')
    p.add_argument('--hz',type=int,choices=[7680,15360,30720],default=7680,help='cycle or transmission sampling rate, never applied to ground trials')
    p.add_argument('--reference-search',action='store_true',
          help='use the earlier bounded lookup to reproduce the 20 micrometre control')
    p.add_argument('--reference-guide',action='store_true',help='use the earlier chord representation as a geometric control')
    arg=p.parse_args();out=arg.out.resolve();v=arg.model
    if arg.action=='separation' and arg.reference_search:p.error('the separation tests need the new contact search')
    if out.exists() or arg.out.is_symlink():p.error('choose a fresh destination')
    if out.is_relative_to(home):p.error('place the trial outside the delivered interface directory')
    if arg.action=='ground'and arg.hz!=7680:p.error('paired ground cases use 7680 Hz. Use 地面.py for a separate refinement.')
    out.parent.mkdir(exist_ok=True,parents=True)
    reserve=314 if arg.action=='ground'else 306
    if shutil.disk_usage(out.parent).free<reserve*2**30:p.error('not enough work space to preserve the 300 GiB reserve')
    out.mkdir()
    reference=out/'frozen';build=out/'model';results=out/'evidence'
    results.mkdir()
    digest=materialize(reference)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    env.pop('PYTHONPATH',None)
    def execute(script,*args,log=None):
        task=[sys.executable,'-Bu',str(home/script),*map(str,args)]
        print('Running',Path(script).stem,flush=True)
        sp.run(task,cwd=home,check=True,env=env,stdout=log,stderr=sp.STDOUT if log else None)
    extra=[]if v=='TE'else['--sample']
    guide_base=build if arg.reference_guide else out/'guide_base'
    original=guide_base if arg.reference_search else out/'reference_model'
    execute('构建副本.py',reference/'assembly',original,'--model',v,*extra,'--slip',64)
    if not arg.reference_search:execute('程序/分离复查.py',original,guide_base)
    if not arg.reference_guide:execute('程序/导向包络.py',guide_base,build,'--div',4)

    model=read(build/'model_provenance.json')
    require(model['target']==v and model['control_unchanged'] and model['source_nq']==24,'B4 identity')
    require(model['metal_pairs']==(128 if v in ('C','TE')else 0),'terminal count')
    require('incident_support'in model and model['metal_sliding']['corrector_iterations']==64 and model['metal_law']['forecast_um']==20,'contact formulation')
    require(('observed_turn'in model)==(v!='TE'),'component family')
    for name,x in model['diff'].items():
        if x['output']:require(x['output']==sha(build/name),name)
    require('geometry_indices'in model and ('guide_envelope'in model)==(not arg.reference_guide),'geometry lookup')
    require(('separation'in model)==(not arg.reference_search),'search selection')
    rec=dict(action=arg.action,model=v,provenance=sha(build/'model_provenance.json'),input_archive=digest)
    if v in ('C','TE'):
        execute('程序/八例核查.py',build,reference,out/'runs','--report',results/'八例','--only-check')
    if arg.action=='geometry':
        execute('程序/编号检具.py',build,'--out',results/'编号')
        if not arg.reference_guide:
            execute('程序/导向重检.py',build,'--out',results/'入口')
        execute('程序/物理回读.py',build,'--out',results/'几何')
        execute('程序/导程互易.py',build,'--step','.5','1','.25','--out',results/'导程回读')
        execute('程序/牙端虚功.py',build,'--out',results)
    if arg.action=='separation':
        for task in ['分离验证','分离扰动','法向力矩']:
            execute('程序/'+task+'.py',build,'--out',results/'局部分离')
        report=read(results/'局部分离/局部核查.json')
        rec.update(complete=report['geometric_violations']==0,frames=report['rows'])
        if not arg.reference_guide:
            execute('程序/局部接续.py',build,'--out',results/'起牙')
            repeat=read(results/'起牙'/(v+'_接续.json'))
            require(repeat['provenance']==rec['provenance']and repeat['N']==rec['frames'],'contact history comparison')
            require(repeat['reindexed']==repeat['cleared'] and not repeat['unresolved'],'separation release')
            rec.update(restart_samples=repeat['reindexed'],restart_worst=repeat['maximum_cold_warm_difference'])
    if arg.action=='cycle':
        execute('程序/整圈转动.py',build,'--hz',arg.hz,'--out',results/'装配台架')
        d=read(results/'装配台架'/f'{v}_free_{arg.hz}.json')
        rec.update(complete=d['cycle_ok'],stopped=d['error'])
        if d.get('loosen'):rec.update(near_stops=[d[direction]['in_travel']for direction in ['tighten','loosen']])
    if arg.action=='transmission':
        execute('程序/丝杠校力.py',build,'--hz',arg.hz,'--out',results/'传力')
        rows=[read(f)for f in (results/'传力').glob('*.json')]
        rec.update(complete=len(rows)==6 and all(not r['error']and not r['warnings']and r['expected']==r['solved']for r in rows))
    if arg.action=='ground':
        tag=v+'_'+arg.case;run=out/'runs'/tag;log=out/'runs'/(tag+'.log')
        if v in ('C','TE'):
            execute('程序/八例核查.py',build,reference,run.parent,'--report',results/'八例','--cases',arg.case)
        else:
            run.parent.mkdir(exist_ok=True)
            key,supply,*flags=arg.case.split('_')
            settings=build/('preset.toml'if flags else 'settings.toml')
            with log.open('x')as sink:
                execute('程序/地面.py',build,run,'--settings',settings,'--id',key,'--supply',supply,'--sub','4','--args','--condition','standard',log=sink)
        r=read(run/'result.json')
        execute('程序/逐步补查.py',run,'--out',results/'逐步')
        execute('程序/接触守恒.py',run,'--out',results/'守恒')
        if not arg.reference_search:
            execute('程序/分离记录.py',build,run,'--out',results/'逐步分离')
            proof=read(results/'逐步分离'/(tag+'.json'))
            rec.update(local_search=proof['activated'],local_support_checks=proof.get('FCL_tested',0))
        if 'hold'in r:
            execute('程序/整程证据.py',build,run,log,'--out',results/'地面')
            execute('程序/传扭读数.py',build,run,'--out',results/'传扭')
            execute('程序/极值接触面.py',build,run,'--out',results/'极值面')
            if arg.case=='2042_local':execute('程序/'+('偏心实程' if v in ('C','TE')else '无针姿态')+'.py',build,run,'--out',results/'地面')
        rec.update(case=arg.case,controller_outcome=r['outcome'],reason=r.get('reason'),hold='hold'in r,result_sha=sha(run/'result.json'))
    (out/'receipt.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(rec,ensure_ascii=False),flush=True)
    if rec.get('complete')is False:raise SystemExit(2)
if __name__=='__main__':cli()
