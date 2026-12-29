"""Start from the tray. No change to B4 control, policies, safety checks or final scoring.
Optionally retain a secondary load stream in a separate directory for independent review.
"""
from pathlib import Path
import subprocess as sp,sys,argparse,os,shutil,time,hashlib,json
def main():
    p=argparse.ArgumentParser()
    p.add_argument('build',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--id',type=int,default=2042)
    p.add_argument('--supply',choices=['uniform','local','edge'],default='local')
    p.add_argument('--sub',type=int,choices=[1,2,4,8],default=4)
    p.add_argument('--entry-only',action='store_true')
    p.add_argument('--quiet-metrics',action='store_true')
    p.add_argument('--settings',type=Path)
    p.add_argument('--args',nargs=argparse.REMAINDER,default=[])
    a=p.parse_args()
    dest=a.out.resolve();s=a.build.resolve(strict=True);probe=dest.with_name(dest.name+'-meter')
    if dest.exists()or probe.exists():raise FileExistsError('choose a new run')
    if dest.is_relative_to(s):raise ValueError('use separate archive and source directories')
    dest.parent.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(dest.parent).free<(307 if a.sub<=4 else 310)*2**30:raise RuntimeError('retaining 300 GiB free space')
    env={**os.environ,'PYTHONPATH':str(s/'finish')+os.pathsep+str(s),'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    for k in ('B4_M2_TRACE','J35_LOG','KCG_ASSETS','PYTHONHOME','CONNECTOR_TRACE','F_ROD','F_LOAD','F_LAYOUT','F_POLICY','F_CORES','F_CONTACT_FRICTION','F_HAND_MESH','F_HAND_LOG','F_HAND_MU','J_BRIDGE_STRESS','KCG_ORIGINAL','PYTHONOPTIMIZE'):env.pop(k,None)
    probe.mkdir();argv=[sys.executable,'-Bu','main.py']
    op=['--id',str(a.id),'--supply',a.supply,'--sub',str(a.sub),'--out',str(dest)]
    if a.entry_only:op+=['--entry-only']
    if a.settings:op+=['--settings',str(a.settings.resolve(strict=True))]
    if not a.quiet_metrics:env['J35_LOG']=str(probe)
    env['B4_M2_TRACE']=str(probe/'m2_steps.f64')
    print('simulation',s.name,dest.name,'free GiB',round(shutil.disk_usage(probe).free/2**30,2),flush=True)
    sp.run(argv+op+a.args,cwd=s,env=env,check=True)
    for k in ('B4_M2_TRACE','J35_LOG'):env.pop(k,None)
    sp.run(argv+['--verify',str(dest)],cwd=s,env=env,check=True)
    if not a.quiet_metrics:
        sp.run([sys.executable,'-Bu',str(Path(__file__).with_name('峰值.py')),str(dest)],env=env,check=True)
if __name__=='__main__':main()
