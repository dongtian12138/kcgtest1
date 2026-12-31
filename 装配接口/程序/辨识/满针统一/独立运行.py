"""Offline foreground runner shipped beside one frozen S5 source tree.
The experiment name selects an external L profile. No policy reads the
name. No run is resumed, and existing output directories are refused."""
import argparse,sys,os,subprocess as sp,hashlib,json,shutil,tomllib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
M=ROOT/'模型'
def sha(q):
    with q.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(q):return json.loads(q.read_text(encoding='utf8'))
def env():
    e=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MALLOC_ARENA_MAX='2')
    for k in list(e):
        if k.startswith(('J35_','J599_','B4_','F_HAND_','F_CONTACT_'))or k in (
               'PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','F_ORBIT_LEDGER','F_ROD','F_LOAD','J_BRIDGE_STRESS'):
            del e[k]
    return e
def validate():
    assert __debug__
    for row in (ROOT/'校验值.sha256').read_text().splitlines():
        h,k=row.split('  ',1)
        f=ROOT/k
        if not f.is_file()or f.resolve()!=f or not f.is_relative_to(ROOT)or sha(f)!=h:
            raise ValueError('文件校验失败 '+k)
    meta=read(ROOT/'实验.json')
    assert meta['model']=='S5-C' and meta['policy']=='L'
    assert meta['driver']==sha(M/'finish/continuous.cpp')and meta['supervisor']==sha(M/'control/load_guard.hpp')
    assert meta['score']==sha(M/'finish/evaluate.py')
    card=read(M/'model_provenance.json')
    assert card['model_id']=='J599-S5.0'and card['target']=='C'and card['metal_pairs']==128
    for name,b in meta['cases'].items():
        assert sha(ROOT/'条件'/(name+'.toml'))==b['settings']
        assert b['orbit']==b['scene']['mode'].startswith('iss_')
    print('校验通过',meta['version'],meta['model'],'所列条件',len(meta['cases']),flush=True)
    return meta
def build(meta):
    if not shutil.which('nvcc')or not shutil.which('g++'):raise RuntimeError('需要 nvcc 和 g++')
    command=meta['compiler']
    assert command[0]=='nvcc'and command[-2:]==['-o','overlap.o']
    sp.run(command,cwd=M/'finish',env=env(),check=True)
    sp.run([sys.executable,'-Bu','-c',"""import sys,os,mujoco as mj
from ctypes import CDLL
from pathlib import Path
sys.path.insert(0,'finish')
from native import build
from twin.build import compile_unit
from physics.build_surface import prepare
from 光学接口 import install,geo
a=mj.MjModel.from_xml_path('data/grasp.xml')
assert mj.__version__=='3.3.7'
assert (a.nq,a.nv,a.ngeom,a.nmesh,a.nuserdata)==(30,29,1945,1944,1016)
assert a.joint('spin').qposadr[0]==29
assert len(geo(Path.cwd().parent)[0])
for mode in ['entry','prefix','continuous','early','spans']:
 lib=compile_unit(mode) if mode in ['entry','prefix']else build(mode)
 CDLL(str(lib))
 print(mode,lib.name)
print(prepare(Path.cwd()).name)
"""],cwd=M,env=env(),check=True)
def inspect(meta,name):
    profile=ROOT/'条件'/(name+'.toml')
    b=meta['cases'][name]
    val=sp.check_output([sys.executable,'-B','-c',"""import main,profiles,json,sys
from pathlib import Path
s,rows=main.plan(Path(sys.argv[1]))
s['seek']['contact_recovery']=1.
s['seek']=profiles.validate(s['seek'])
print(json.dumps([s,rows],ensure_ascii=False))
""",str(profile)],text=True,cwd=M,env=env())
    settings,rows=json.loads(val)
    assert settings['cell']==b['cell'] and len(rows)==b['count']
    assert hashlib.sha256(json.dumps([settings,rows],sort_keys=True,ensure_ascii=False).encode()).hexdigest()==b['expanded']
    print(name,b['scene']['mode'],b['scene']['condition'],len(rows),'条预设动作',flush=True)
    return profile,settings,rows
def memory():
    return int(next(u for u in Path('/proc/meminfo').read_text().splitlines()if u.startswith('MemAvailable:')).split()[1])*1024
def run(meta,name,out):
    b=meta['cases'][name]
    if out.exists()or not out.parent.is_dir():raise ValueError('指定一个新的运行目录')
    if shutil.disk_usage(out.parent).free<=311*2**30 or memory()<7*2**30:raise RuntimeError('先预留运行和系统资源')
    if not (M/'finish/overlap.o').exists():build(meta)
    profile,settings,actions=inspect(meta,name)
    out.mkdir();g=out/'传感';(g/'camera').mkdir(parents=True)
    p=out/'整程'
    args=[sys.executable,'-Bu',ROOT/'环境入口.py',M/'main.py','--policy','L','--condition',b['scene']['condition'],
          '--settings',profile,'--id',str(b['id']),'--supply',b['supply'],'--sub','4','--out',p,'--layout','assist','--cores','32']
    if b['orbit']:args.append('--orbit')
    e=env();e.update(J35_LOG=str(g),J35_BEARING_LOG=str(g/'bearing.f64'),J35_CAMERA_LOG=str(g/'camera'),
            J35_REPLAY_DISPLAY=str(ROOT),J599_INLET_TRACE=str(g/'inlet.f64'))
    with sp.Popen(args,cwd=M,env=e)as proc:
        while proc.poll()is None:
            if shutil.disk_usage(out).free<305*2**30 or memory()<4.5*2**30:
                proc.terminate();proc.wait();raise RuntimeError('余量不足，本次单独运行已停')
            try:proc.wait(timeout=5)
            except sp.TimeoutExpired:pass
        if proc.returncode:raise RuntimeError('运行退出码 '+str(proc.returncode))
    a=read(p/'input.json')
    assert a['settings']==settings and a['scene']==b['scene']
    assert not any(a[k]for k in ('entry_only','pickup_only','branch','parent','reuse','from_grasp'))
    assert read(p/'harness.json')['core_count']==32
    if (p/'finish/request.json').exists():assert read(p/'finish/request.json')['actions']==actions
    sp.run([sys.executable,'-Bu',M/'main.py','--verify',p],cwd=M,env=e,check=True)
    print('原生结果',read(p/'result.json')['outcome'],p/'result.json')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('不允许停用校验断言')
    parser=argparse.ArgumentParser(description='离线检查、编译或单次从托盘起步')
    parser.add_argument('action',choices=['check','build','plan','run'])
    parser.add_argument('case',nargs='?',default='C_L01')
    parser.add_argument('--out',type=Path)
    opt=parser.parse_args();info=validate()
    if opt.action=='build':build(info)
    if opt.action=='plan':inspect(info,opt.case)
    if opt.action=='run':
        if opt.out is None:parser.error('run 必须有 --out')
        run(info,opt.case,opt.out.resolve())
