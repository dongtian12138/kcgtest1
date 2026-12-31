"""Local bundle entry point. Only the scenario constructor reads an ID.
No per-input action table, no reuse of states, and no device connection."""
from pathlib import Path
import os,sys,json,argparse,shutil,subprocess,hashlib,math,tempfile
here=Path(__file__).resolve().parent;model=here/'模型'
def sha(p):
    with p.open('rb')as g:return hashlib.file_digest(g,'sha256').hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def verify():
    seal=read(here/'控制清单.json')
    for name,h in seal['assets'].items():
        f=here/name
        assert f.resolve().is_relative_to(here) and sha(f)==h,name
    assert sha(here/'共用控制.toml')==seal['common_toml']
    a=read(model/'model_provenance.json')
    assert a['target']=='A' and a['metal_pairs']==0 and a['version']==seal['connector']
    assert all(sha(model/k)==h for k,h in seal['sources'].items())
    assert len(seal['sources'])==155 and canonical(seal['sources'])==seal['model_build']
    return seal
def recipe(task):
    # No access to IDs, supply distributions, or outcomes here.
    assert set(task)=={'half_arc_deg','cable_turn_deg','seconds'}
    assert all(type(v)in (int,float) and math.isfinite(v)and v>0 for v in task.values())
    assert task['half_arc_deg']<=180.
    settings=dict(finger_cap_nm=4.,ring_grip_mu=.45,**task)
    return '[cell]\n'+''.join(f'{k} = {settings[k]}\n' for k in sorted(settings))+'\n'+(here/'共用控制.toml').read_text()
def test_plan(seal,job,f):
    import main
    f.write_text(recipe(job['task']),encoding='utf-8')
    cfg,rows=main.plan(f)
    cfg['seek']['contact_recovery']=1.
    cfg['seek']=main.profiles.validate(cfg['seek'])
    assert canonical({k:cfg[k]for k in ('seek','turn')})==seal['settings']
    assert canonical(rows)==seal['actions']and len(rows)==489
    if 'toml'in job:assert sha(f)==job['toml']
    return cfg
def external(p):
    a=read(p)
    assert set(a)=={'id','supply','task'}and type(a['id'])is int and 0<=a['id']<2048
    assert a['supply']in ('uniform','edge','local')
    return a
def clean():
    env={k:v for k,v in os.environ.items()if not k.startswith(('J35_','F_','B4_'))and k not in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','KCG_ORIGINAL','J_BRIDGE_STRESS')}
    env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='2',PYTHONDONTWRITEBYTECODE='1')
    return env
def start():
    if not __debug__:raise SystemExit('核验须启用断言')
    if sys.version_info<(3,11):raise SystemExit('需要 Python 3.11 或更新版本')
    p=argparse.ArgumentParser(description='地面仿真，默认只核验输入与动作表。')
    p.add_argument('--check-build',action='store_true',help='在当前目录编译并比对本地仿真库')
    g=p.add_mutually_exclusive_group();g.add_argument('--case',help='登记来料，例如 A_L01')
    g.add_argument('--scene',type=Path,help='其他地面任务 JSON')
    p.add_argument('--out',type=Path,help='全新输出目录。指定后才执行整程')
    args=p.parse_args();seal=verify();jobs=read(here/'任务.json')
    sys.path.insert(0,str(model));sys.path.insert(0,str(model/'finish'))
    with tempfile.TemporaryDirectory()as temp:
        work=Path(temp)/'motion.toml'
        for name,job in jobs.items():
            test_plan(seal,job,work);print(name,job['id'],job['supply'],seal['settings'][:16],seal['actions'][:16])
        if args.check_build:
            from native import build
            from twin.build import compile_unit
            from physics.build_surface import prepare
            from 光学接口 import geo
            import mujoco
            assert mujoco.__version__=='3.3.7'
            geo(here)
            paths=[compile_unit(n)for n in ['entry','prefix']]+[build(n)for n in ['early','spans','continuous']]+[prepare(model)]
            for f in paths:
                h=sha(f)
                status='与原库一致' if h in seal['compiled'].values()else '本机重编译版本，不能并入原记录'
                print(f.name,h[:14],status)
        if args.out is None:
            if args.scene:test_plan(seal,external(args.scene),work)
            print('已核对模型、参数、动作表。未启动装配。');return
        if not(args.case or args.scene):p.error('需选择一个 --case 或 --scene')
        job=jobs[args.case]if args.case else external(args.scene)
        test_plan(seal,job,work)
        dst=args.out.resolve();meter=dst.with_name(dst.name+'-meter')
        assert not(dst.exists()or meter.exists())and not dst.is_relative_to(model)
        dst.parent.mkdir(exist_ok=True,parents=True)
        if shutil.disk_usage(dst.parent).free<308*2**30:raise SystemExit('空间不足以执行整程并保留 300 GiB 余量')
        meter.mkdir();(meter/'camera').mkdir()
        conf=meter/'settings.toml';shutil.copyfile(work,conf)
        env=clean();env.update(J35_REPLAY_DISPLAY=str(here),J35_LOG=str(meter),J35_CAMERA_LOG=str(meter/'camera'),J35_BEARING_LOG=str(meter/'bearing.f64'))
        call=[sys.executable,'-Bu',model/'main.py','--policy','L','--condition','standard','--settings',conf,
              '--id',str(job['id']),'--supply',job['supply'],'--sub','4','--out',dst,'--layout','assist','--cores','32']
        subprocess.run(call,cwd=model,env=env,check=True)
        a=read(dst/'input.json');r=read(dst/'result.json');print('原始判定',r['outcome'])
        assert not any(a[k]for k in ('parent','branch','reuse','from_grasp','entry_only','pickup_only'))
        assert canonical({k:a['settings'][k]for k in ('seek','turn')})==seal['settings']
        for k,h in a['source'].items():assert seal['sources'][k]==h
        if (dst/'finish/request.json').is_file():
            q=read(dst/'finish/request.json');assert canonical(q['actions'])==seal['actions']
            if q['lib']not in seal['compiled'].values():print('本次为本机重编译版，未纳入原验证。')
        print('本次仿真已结束，原始结果保存在',dst/'result.json',flush=True)
        check=subprocess.run([sys.executable,'-Bu',model/'main.py','--verify',dst],env=clean(),cwd=model,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (meter/'原核验.log').write_bytes(check.stdout)
        print(check.stdout.decode('utf-8','replace'),end='')
        if check.returncode:
            print('原核验器未接受此记录，按未通过保留。返回码',check.returncode,'原始日志',meter/'原核验.log',flush=True)
            raise SystemExit(check.returncode)
        if 'hold'in r:print('末 3 秒止口反力范围 N',r['hold']['stop_normal_sum_N'])
        print('这是独立复跑。未执行额外 60 秒观察，也未并入既有结果。')
if __name__=='__main__':start()
