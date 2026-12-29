"""Run two-way mated motion in the middle threads, with or without pin contacts.
Separate from end-stop tests. Compare actual travel on both legs."""
from 平衡复验 import *
import 平衡复验 as direct
import concurrent.futures,shutil
S=TEMP/'牙中段'
def build_stroke():
    S.mkdir(exist_ok=True,parents=True)
    direct.folder=S
    direct.prepare()
    p=S/'rig.cpp';text=p.read_text()
    # Stop rotation on measured shaft angle only. No axial law.
    assert text.count('press_duration>=.03 || turn>550.*rad')==1
    text=text.replace('press_duration>=.03 || turn>550.*rad','press_duration>=.03 || turn>300.*rad')
    p.write_text(text)
    sdk=Path(mj.__file__).parent;dll=S/'coupled.so'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','-march=native','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(S),'-I'+str(here),'-I'+str(M/'physics'),'-I'+str(M/'finish'),'-I'+str(M/'control'),p,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    print('stroke',sha(p),sha(dll))
def job(par):
    stage,i=par.split(':')
    folder=S if stage=='中' else TEMP/'独立平衡'
    from 配对运行 import cases
    tag=cases[int(i)][0]
    if (folder/(tag+'.json')).exists():
        print(stage,i,tag,'already present',flush=True);return
    assert not (folder/(tag+'.f64')).exists()
    with (folder/(tag+'.log')).open('x') as f:
        p=sp.run([sys.executable,'-Bu',__file__,'one',stage,i],stdout=f,stderr=sp.STDOUT)
    print(par,tag,p.returncode,flush=True)
if __name__=='__main__':
    from 配对运行 import cases
    if sys.argv[1]=='build':build_stroke()
    elif sys.argv[1]=='one':
        stage=sys.argv[2]
        if stage=='中':direct.folder=S
        direct.once(cases[int(sys.argv[3])])
    else:
        with concurrent.futures.ThreadPoolExecutor(int(sys.argv[1]))as pool:
            list(pool.map(job,sys.argv[2:]))
