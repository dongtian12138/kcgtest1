"""Verify the original final three seconds byte for byte before extending
the observation by 57 s. All motion and action limits stay frozen."""
from 公用 import *
import numpy as np,inspect
from 保持复核 import matrix
import 离手保持 as base
def compile_only(model,directory):
    c=inspect.getsource(base.library)
    a="'-fPIC','-shared','-I'+str(f)"
    assert c.count(a)==1
    n=dict(base.library.__globals__)
    exec(compile(c.replace(a,"'-fPIC','-shared','-fno-gnu-unique','-Wl,-Bsymbolic','-I'+str(f)"),'<isolated hold>','exec'),n)
    return n['library'](model,directory)
def extend(v,t):
    p,g,o=paths(v,t);m=cmodel(v)
    assert spec(v)['root']==read(o/'实际装载.json')['program']
    z=read(o/'整程.json')
    assert z['short_verified'] and z['original']=='SEATED_AND_LOADED'and z['record']==sha(p/'result.json')
    orb=(p/'orbit.json').exists()
    suffix=D/v/'延长'/t
    os.environ.pop('F_ORBIT_LEDGER',None)
    assert 'J35_SLICE'not in os.environ
    if orb:os.environ['F_ORBIT_LEDGER']=str(suffix/'orbit.f64')
    target=O/v/'延长'
    env=dict(base.evaluate.__globals__,library=compile_only)
    src=inspect.getsource(base.evaluate)
    # The detached extension writes under 1 GiB on this model. Require
    # seven GiB over the user's hard floor even when a primary launch
    # is waiting for additional capacity. This substitution affects no
    # mechanical input, time sample, observation or acceptance rule.
    quota='shutil.disk_usage(e).free>310*2**30'
    assert src.count(quota)==1
    src=src.replace(quota,'shutil.disk_usage(e).free>307*2**30')

    exec(compile(src,'<identical mechanical criteria>','exec'),env)
    from 止推顺序 import aligned
    from 保持读取 import references
    with aligned(v,t)as journal, references(v,t)as (resolve,restored):
        # Only the reference byte reader differs from the old observer.
        # The original drive, the extension and all compared columns stay.
        native_matrix=env['matrix'];native_digest=env['digest']
        def address(path):return journal if path==g/'bearing.f64' else resolve(path)
        env['matrix']=lambda path,*args:native_matrix(address(path),*args)
        env['digest']=lambda path,*args:native_digest(address(path),*args)
        env['evaluate'](D/v,t,target)
    doc=read(target/(t+'.json'))
    assert doc['rows']==460800 and doc['shared_steps']>=23040
    assert doc['evidence']==sha(p/'result.json')and len(doc['streams'])==8 and all(r['matched']for r in doc['streams'].values())
    assert sha(m/'finish/evaluate.py')==sha(published(v)/'finish/evaluate.py')
    assert sha(p/'manifest.json')==read(o/'实际装载.json')['manifest']
    extra={}
    if orb:
        data=matrix(p/'orbit.f64',42);continued=matrix(suffix/'orbit.f64',42)
        count=len(continued)-57*240
        assert count>=720
        assert sha(p/'orbit.f64')==read(p/'manifest.json')['orbit.f64']
        assert np.array_equal(data[-count:],continued[:count])
        assert np.isfinite(continued).all()and np.all(np.diff(continued[:,38])==1)
        assert np.all(np.abs(np.diff(continued[:,0])-1./240.)<2.e-7)
        assert np.max(np.abs(continued[:,25:28]))>0
        extra=dict(rows=len(continued),matched=count,raw=sha(suffix/'orbit.f64'),source=sha(p/'orbit.f64'),
             diagnostic_peak_m_s2=float(np.max(np.linalg.norm(continued[:,25:28],axis=1))))
    complete=doc['windows'][-1]
    assert complete['total']==460800
    passed=bool(doc['observed'] and complete['supported'] and complete['pair_min']==128 and not complete['bad_steps'])
    name='finish/station.hpp'
    marker=m/name
    rec=dict(trial=t,version=v,software=sha(Path(__file__)),inspector=sha(AD/'程序/辨识/复握/离手保持.py'),
            origin=sha(o/'整程.json'),result=sha(target/(t+'.json')),orbit=extra,summary=complete,
            matched=doc['shared_steps'],metal_pairs=128,observed=passed,history_128=('p.interface.reversed[n]'in marker.read_text()if not fifth(v)else ('mjSTATE_INTEGRATION'in marker.read_text()and spec(v)['physical_history']==1016)),
            serializer=sha(marker),bearing_index=sha(o/'止推原始顺序.json'),primary_unchanged=True)
    if restored:
        rec['reference_decode']=dict(streams=restored,reader=sha(HERE/'保持读取.py'))
    write(o/'保持60秒.json',rec)
    print(v,t,passed,complete['bad_steps'],complete['low_stop_N'],complete['low_thread_N'],complete['pair_min'])
if __name__=='__main__':assert __debug__;extend(*sys.argv[1:])
