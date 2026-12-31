"""Re-use the original self-contained L runner. Update only the instructions
for this family of controller versions. No simulation results in the bundle."""
from 支点 import *
from 整程入口 import identity
import 生成本机包, 包内回读, subprocess as sp,zipfile
def export(u,v):
    spec=identity(u.parents[1],v)
    assert all(not a['extra']for a in spec['cases'])
    assert spec['changes']==['finish/continuous.cpp','finish/光学接口.py']
    old=生成本机包.here
    folder=HERE
    # The legacy builder finds the recipe and runner relative to 'here'.
    with tempfile.TemporaryDirectory()as t:
        plant=Path(t)
        (plant/'统一仿真.py').symlink_to(old/'统一仿真.py')
        (plant/'本机说明.md').symlink_to(folder/'本机说明.md')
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
