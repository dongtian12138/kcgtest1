from 对接台 import *
import 对接台 as base
folder=TEMP/'独立平衡'
def prepare():
    folder.mkdir(exist_ok=True)
    a=extract()
    assert a.count('mj_step2(m,d);')==2
    i=a.rfind('mj_step2(m,d);')
    a='#include "三维求解.hpp"\n'+a[:i]+'fixture_check::equilibrium(m,d);'+a[i+len('mj_step2(m,d);'):]
    (folder/'contact_copy.hpp').write_text(a)
    c=(here/'对接台.cpp').read_text()
    c=c.replace('        return 0;','''        using namespace fixture_check;
        std::printf("balance %ld %ld %d %.12g %.12g\\n",steps,niter,max_iter,worst_f,worst_t);
        return 0;''')
    (folder/'rig.cpp').write_text(c)
    sdk=Path(mj.__file__).parent;dll=folder/'coupled.so'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','-march=native','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(folder),'-I'+str(here),'-I'+str(M/'physics'),'-I'+str(M/'finish'),'-I'+str(M/'control'),folder/'rig.cpp',sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    print(sha(dll),sha(folder/'contact_copy.hpp'))
def once(c):
    tag,mask,v,F,phase,hz,K=c
    base.TEMP=folder
    base.extract=lambda:(folder/'contact_copy.hpp').read_text()
    return run(tag,mask,v,F,phase,hz,K,.022*math.sqrt(K/10.),1.2,2.)
if __name__=='__main__':
    from 配对运行 import cases
    if sys.argv[1]=='build':prepare()
    else:once(cases[int(sys.argv[1])])
