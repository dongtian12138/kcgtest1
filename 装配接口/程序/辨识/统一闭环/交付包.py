"""Re-use the original self-contained L runner. Update only the instructions
for this family of controller versions. No simulation results in the bundle."""
from 支点 import *
from 整程入口 import identity
import 生成本机包, 包内回读, subprocess as sp,zipfile
def export(u,v):
    spec=identity(u.parents[1],v)
    assert all(not a['extra']for a in spec['cases'])
    from 配置核对 import model_rules
    model_rules(spec)
    old=生成本机包.here
    folder=HERE
    # The legacy builder finds the recipe and runner relative to 'here'.
    with tempfile.TemporaryDirectory()as t:
        plant=Path(t)
        (plant/'统一仿真.py').symlink_to(old/'统一仿真.py')
        intro=(folder/'本机说明.md').read_text()
        if spec.get('proof_measure')=='stroke_work':
            intro+=f"""
## {v} 的共同策略

所有来料使用同一控制逻辑和动作表。载荷上升导致主旋减速时，三指继续闭合的正增量按相同比例缩小，保护和退让不受这一系数削弱。三指名义牵引按各自桥矩估计，单指在估计总量中最多计入一半。这一量只供控制器筛查。

在有方向、实测轴向反应与三桥反馈的前提下，复探是否做了足够的功按整段实际角位移积分判断。中段保留信号可观测性检查。双相机也必须相容。力矩峰、工作量和可见性决定能否发出撤离指令。真正的机械完成需另外核对止口、工作牙、撤手轨迹和保持载荷。

登记文件摘要为 `{sha(BASE.parent/v/'统一登记.json')}`。包内不包含历史检查点、工况专用控制程序、试验成功标志或在线备用策略。
"""
        (plant/'本机说明.md').write_text(intro)

        生成本机包.here=plant
        try:生成本机包.build(u,v)
        finally:生成本机包.here=old
def verify(u,v):
    folder=u/'打包试读';bundle='J599-'+v+'-地面统一控制'
    folder.mkdir(exist_ok=True)
    p=folder/bundle
    assert not p.exists()
    with zipfile.ZipFile(W/'交付件/同版地面'/(bundle+'.zip'))as z:
        assert all((folder/n).resolve().is_relative_to(p) for n in z.namelist())
        z.extractall(folder)
    env={k:x for k,x in os.environ.items() if not k.startswith(('PYTHON','J35_'))}
    sp.run([sys.executable,'-B','统一仿真.py','--check-build'],cwd=p,env=env,check=True)
    包内回读.profile(u,v)
if __name__=='__main__':
    assert __debug__
    assert sys.argv[3]in ('build','check')
    (export if sys.argv[3]=='build'else verify)(Path(sys.argv[1]).resolve(),sys.argv[2])
