"""Repeat tests close to the initial flank to avoid an uncontrolled 1.6 mm drop.
Keep both original failures and all contact thresholds."""
from 平衡复验 import *
from concurrent.futures import ThreadPoolExecutor
B=TEMP/'近牙'
def prepare_close():
    B.mkdir(exist_ok=True)
    x=extract(); i=x.rfind('mj_step2(m,d);')
    assert i>0
    x='#include "三维求解.hpp"\n'+x[:i]+'fixture_check::equilibrium(m,d);'+x[i+len('mj_step2(m,d);'):]
    (B/'contact_copy.hpp').write_text(x)
    c=(here/'对接台.cpp').read_text().replace('d->qpos[0]=-6.4;', 'd->qpos[0]=-7.93;')
    c=c.replace('press_duration>=.03 || turn>550.*rad','press_duration>0. || turn>300.*rad')
    c=c.replace('            double err=std::abs', '''            if(it==0)check(p.nthread==0 && F[THREAD]==0.,"initial tooth contact");
            double err=std::abs''')
    c=c.replace('        return 0;','''        using namespace fixture_check;
        std::printf("balance %ld %ld %d %.12g %.12g\\n",steps,niter,max_iter,worst_f,worst_t);
        return 0;''')
    p=B/'rig.cpp';p.write_text(c)
    sdk=Path(mj.__file__).parent;dll=B/'coupled.so'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','-march=native','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(B),'-I'+str(here),'-I'+str(M/'physics'),'-I'+str(M/'finish'),'-I'+str(M/'control'),p,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    print('near',sha(p),sha(dll))
def work(i):
    n=tests[i][0]
    with (B/(n+'.log')).open('x') as f:
        p=sp.run([sys.executable,'-Bu',__file__,'one',str(i)],stdout=f,stderr=sp.STDOUT)
    print(n,p.returncode,flush=True)
tests=[('无针',9,30,2,0,7680,10),('无针加密',9,30,2,0,15360,10),('无针软握',9,30,2,0,7680,3),('无针硬握',9,30,2,0,7680,30)]
if __name__=='__main__':
    if sys.argv[1]=='build':prepare_close()
    elif sys.argv[1]=='one':
        import 平衡复验 as inner
        inner.folder=B;inner.once(tests[int(sys.argv[2])])
    else:
        with ThreadPoolExecutor(int(sys.argv[1]))as pool:list(pool.map(work,map(int,sys.argv[2:])))
