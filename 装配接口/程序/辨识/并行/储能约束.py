"""Turn-only drive allocation based on the observed non-radial force.
Keep the baseline supervisor, command slew and contact physics. Bound the
positive spring travel using the same Hall and axial sign as the L observer.
The motor-side estimate cannot certify a fingertip force on its own.
"""
from pathlib import Path
import inspect,sys,os
import 转动分配 as ref
from 转动分配 import one
def recompile(model,template,dest):
    f=inspect.getsource(ref.compile_only)
    a=f.index("    key='                const double T=")
    b=f.index("    (dest/'load_guard.hpp').write_text(s)",a)
    f=f[:a]+'    s=allocation(s)\n'+f[b:]
    env=dict(vars(ref),__file__=__file__,allocation=allocation)
    exec(compile(f,'<allocation>','exec'),env)
    env['compile_only'](model,template,dest)
def allocation(s):
    key='                        stored=std::min(stored,Q/stiff[k]-tick/2.);'
    return one(s,key,key+'''
                        if(flat_finish && balanced){
                            // Force estimate in newtons. Motor moment arm
                            // in metres; compression and stored error in rad.
                            // Positive axial support subtracts from flexion
                            // effort. No credit for axial tension increasing
                            // the permissible drive above the previous bound.
                            const double work=.16282*projected-.07803*e.axial[k];
                            const double permitted=std::max(0.,work/stiff[k]-tick/2.);
                            stored=std::min(stored,permitted);
                        }''')
def test(m,r,src,dest):
    if not(dest/'plan.json').exists():recompile(m,src.parent,dest)
    for run in [ref.run,ref.verify]:
        fn=inspect.getsource(run).replace("'steady'","'effort'")
        env=dict(vars(ref),__file__=__file__);exec(compile(fn,'<effort-test>','exec'),env)
        if run==ref.run:
            if not(dest/'effort/run.json').exists():env['run'](m,r,src,dest)
        else:env['verify'](src,dest)
if __name__=='__main__':
    assert __debug__
    test(*[Path(p).resolve()for p in sys.argv[1:5]])
