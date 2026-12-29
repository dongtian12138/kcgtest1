"""Control only the bench spindle speed; solve both axial coordinates freely.
No spindle control or observed contact from this test enters an assembly policy."""
from 平衡复验 import *
import 对接台 as base
from concurrent.futures import ThreadPoolExecutor
PTH=TEMP/'等速'
def change(t,a,b):
    assert t.count(a)==1,a
    return t.replace(a,b)
def prepare_rig():
    PTH.mkdir(parents=True,exist_ok=True)
    s=(here/'三维求解.hpp').read_text()
    s=change(s,'        return r;','''        // The spindle carries the rotational reaction. Its speed is prescribed.
        r[2]=0.;
        return r;''')
    s=change(s,'        return H;','''        H[2]=H[5]=H[6]=H[7]=0.;H[8]=1.;
        return H;''')
    s=change(s,'d->qacc_warmstart[1],d->qacc_warmstart[2]','d->qacc_warmstart[1],0.')
    s=change(s,'    mj_implicit(m,d);',"""    // Supply the spindle's reaction. implicitfast uses qfrc_smooth,
    // so the balance must be present in both the input and the force cache.
    double inertial[3];mj_mulM(m,d,inertial,x.data());
    const double effort=inertial[2]-d->qfrc_constraint[2]-d->qfrc_smooth[2];
    d->qfrc_applied[2]+=effort;d->qfrc_smooth[2]+=effort;
    mj_implicit(m,d);""")
    (PTH/'spindle.hpp').write_text(s)
    a=extract()
    i=a.rfind('mj_step2(m,d);')
    assert i>0
    a='#include "spindle.hpp"\n'+a[:i]+'fixture_check::equilibrium(m,d);'+a[i+len('mj_step2(m,d);'):]
    (PTH/'contact_copy.hpp').write_text(a)
    c=(here/'对接台.cpp').read_text()
    c=change(c,'press_duration>=.03 || turn>550.*rad','press_duration>0. || turn>550.*rad')
    c=change(c,'            const double q=d->qpos[2],dq=d->qvel[2]', '''            d->qvel[2]=rate_now;
            const double q=d->qpos[2],dq=d->qvel[2]''')
    i=c.index('            const double tau=std::clamp')
    j=c.index('            double F[GROUPS]',i)
    c=c[:i]+'''            d->qfrc_applied[2]=0.;
            do_step(p);
            const double tau=1.e-6*d->qfrc_applied[2];
            check(std::abs(d->qvel[2]-rate_now)<1.e-11,"spindle tracking");
'''+c[j:]
    c=change(c,'        return 0;','''        using namespace fixture_check;
        std::printf("balance %ld %ld %d %.12g %.12g\\n",steps,niter,max_iter,worst_f,worst_t);
        return 0;''')
    p=PTH/'rig.cpp';p.write_text(c)
    sdk=Path(mj.__file__).parent;dll=PTH/'coupled.so'
    sp.run(['g++','-std=c++17','-O3','-fPIC','-shared','-march=native','-ffp-contract=off','-I'+str(sdk/'include'),'-I'+str(PTH),'-I'+str(here),'-I'+str(M/'physics'),'-I'+str(M/'finish'),'-I'+str(M/'control'),p,sdk/'libmujoco.so.3.3.7','-Wl,-rpath,'+str(sdk),'-o',dll],check=True)
    print('spindle',sha(dll))
tests=[
 ('无针',9,30.,2.,0,7680,2.),('满针',15,30.,2.,0,7680,2.),
 ('无针加密',9,30.,2.,0,15360,2.),('无针换相',9,30.,2.,60.,7680,2.),
 ('无针慢速',9,13.,2.,0,7680,2.),('无针轻压',9,30.,.5,0,7680,.5),
 ('无针预压',9,30.,5.,0,7680,5.),('无针无助力',9,30.,0.,0,7680,0.),
 ('无针同向压',9,30.,2.,0,7680,-2.),('无针换相加密',9,30.,2.,60.,15360,2.)]
def trial(i):
    tag=tests[i][0]
    if (PTH/(tag+'.json')).is_file():
        return
    assert not (PTH/(tag+'.f64')).exists()
    with (PTH/(tag+'.log')).open('x')as out:
        p=sp.run([sys.executable,'-B',__file__,'one',str(i)],stdout=out,stderr=sp.STDOUT)
    print('status',tag,p.returncode,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='build':prepare_rig()
    elif sys.argv[1]=='one':
        base.TEMP=PTH
        base.extract=lambda:(PTH/'contact_copy.hpp').read_text()
        tag,mask,rate,F,phase,hz,pull=tests[int(sys.argv[2])]
        run(tag,mask,rate,F,phase,hz,0.,0.,0.,pull)
    else:
        with ThreadPoolExecutor(int(sys.argv[1]))as pool:list(pool.map(trial,map(int,sys.argv[2:])))
