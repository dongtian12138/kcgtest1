"""Build and validate the two new connector designs in the registered
dual-environment L project. No use of a saved pose as an initial condition.
Requires a local copy of the complete original L study (including tools).
"""
from pathlib import Path
import os,sys,shutil,tempfile,subprocess as sp,hashlib,json,argparse
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'程序/辨识'))
from 整程 import setup,sha,read
def call(cmd,*args):
    p=Path(cmd)if Path(cmd).is_absolute()else root/cmd
    env={k:v for k,v in os.environ.items()if k not in ['PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','J35_LOG','B4_M2_TRACE','KCG_ORIGINAL']}
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sp.run([sys.executable,'-Bu',str(p),*map(str,args)],cwd=root,check=True,env=env)
def build(L,out,k):
    if out.is_relative_to(root)or out.is_relative_to(L):raise ValueError('Use a separate study folder')
    model=out/k/'模型';s=L/'辨识/控制器'
    out.mkdir(exist_ok=True,parents=True)
    audit=out/'核验'
    if model.exists():return model
    if shutil.disk_usage(out).free<312*2**30:raise OSError('300 GiB reserve')
    model.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=model.parent)as d:
        w=Path(d)
        p,q,r=[w/j for j in ['import','cable','rear']]
        call('程序/实手/构建.py',s,p,'--model',k)
        call('程序/实手/校准.py',p,q)
        call('程序/尾部接触.py',q,r)
        call('程序/辨识/配合.py',L,r,w/'L')
        call('程序/辨识/成像.py',w/'L',w/'final')
        call('程序/辨识/止推校正.py',w/'final',w/'bearing')
        call('程序/辨识/止推收敛.py',w/'bearing',w/'complete','--closing-friction')
        t=w/'complete'
        call('程序/编号检具.py',t,'--out',audit/'编号')
        call('程序/尾部量规.py',t,q,'--out',audit/'量规')
        call('程序/惯量回读.py',t,'--out',audit/'惯量')
        call('程序/实手/相机与线束.py','--camera',p,q,'--out',audit/'相机')
        call('程序/导向重检.py',t,'--out',audit/'导向')
        t.rename(model)
    for unit in ('prefix','entry','continuous','early','spans','hand'):
        call(L/'工具/构建.py',unit,model)
    return model
def audit(L,model,k,out):
    meta=read(model/'model_provenance.json')
    assert meta['registered_L']['source']==sha(L/'辨识/源码.json')
    assert meta['registered_L']['unmodified_128_pair_check']
    conf=setup(L,model,k,'01')
    stamp=out/'核验/编号'/(k+'.json')
    assert read(stamp)['model_sha']==conf['model']
    if not (meta.get('axial_bearing',{}).get('resolve')and meta.get('prestep_axial',{}).get('closing_friction')):
        raise ValueError('This directory holds a previous research model. Use a fresh location for the corrected model.')
    report=root/'验证/L定版/编号'/(k+'.json')
    if report.is_file():assert read(report)['model_sha']==conf['model'],'not the released geometry and solver'
    return conf
def start(L,k,num,model,out,render):
    key=k+'_L'+num
    if (out/'原始'/key).exists():raise FileExistsError('This run already exists. Keep it as a separate observation.')
    call('程序/辨识/整程.py',L,model,out/'原始',k,num)
    call('程序/辨识/全程止推.py',out/'原始'/key,model,out/'核验')
    call('程序/辨识/验收.py',L,model,out/'原始'/key,out/'核验',out/'记录')
    f=out/'原始'/key
    if (f/'pickup/coordinates.npz').is_file():
        call('程序/辨识/悬停读数.py',model,f,'--out',out/'核验/标定核对/正式')
    if (f/'start/start.json').is_file():
        call('程序/辨识/寻键读数.py',f,'--out',out/'核验/寻键')
        if read(f/'result.json')['outcome']=='STOP_KEY':
            call('程序/辨识/直推检具.py',out/'记录'/key,out/'核验','--trial',f)
            call('程序/辨识/解析导向.py',out/'记录'/key,out/'核验','--trial',f)
    if read(f/'result.json').get('reason','')in ('LIFT_A_BACK','LIFT_B_BACK'):
        call('程序/辨识/端面读数.py',L,model,f,out/'核验/端面读数')
    if (f/'finish/m2_steps.f64').is_file() and (f/'finish/m2_steps.f64').stat().st_size:
        call('程序/辨识/端面密封.py',model,f,out/'核验/端面密封')
        call('程序/辨识/起牙复核.py',model,f,out/'核验/起牙')
        call('程序/辨识/起牙相位.py',model,out/'核验/起牙'/(key+'.json'),out/'核验/起牙相位')
    if (f/'clearance.json').is_file() and (f/'finish/carry.npz').is_file():
        call('程序/辨识/线束自距.py',f,out/'核验/线束自距')
    if (f/'finish/trajectory.csv.guard').is_file() and (f/'finish/trajectory.csv.guard').stat().st_size:
        call('程序/辨识/反馈复算.py',L,model,f,out/'核验',out/'反馈')
    call('程序/实手/分段指面.py',model,f,'--out',out/'核验/合力面','--resultant')
    if read(f/'result.json').get('hold'):
        call('程序/辨识/撤手条件.py',L,f,out/'核验/撤手条件')
        call('程序/辨识/回矩窗口.py',f,out/'核验')
        call('程序/辨识/制动位姿.py',model,f,out/'核验')
        call('程序/辨识/校正保持.py',L,model,f,out/'核验',out/'延长物理量')
    if render:
        call('程序/辨识/回放/导帧.py',L,out,out/'记录',out/'核验',out/'回放','--case',key,'--index')
        call('程序/辨识/回放/出线复核.py',L,out/'回放',out/'核验',out/'记录','--case',key)
    return read(out/'核验/整程'/(key+'.json'))
if __name__=='__main__':
    if not __debug__:raise SystemExit('use Python without -O')
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('project',type=Path,help='L study root containing 辨识/运行.py')
    a.add_argument('out',type=Path,help='separate destination outside all models')
    a.add_argument('--model',choices=['C','TE','A','B'],required=True);a.add_argument('--case',type=int,choices=range(1,33))
    a.add_argument('--frame-data',action='store_true')
    p=a.parse_args();L=p.project.resolve(strict=True);out=p.out.resolve();k=p.model
    if out.is_relative_to(root)or out.is_relative_to(L):raise ValueError('use separate output folder')
    u=build(L,out,k);rec=audit(L,u,k,out)
    print('registered',rec['variant'],rec['controller'],rec['model'],flush=True)
    if p.case:
        report=start(L,k,f'{p.case:02d}',u,out,p.frame_data)
        print(report['name'],report['grade'],report['reason'],report['forces']['峰N'])
