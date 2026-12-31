"""Release-log adapter: switch only the independent estimate in the two
short loaded windows. The hold, geometry and native evaluator are unchanged."""
from 支点 import *
from 同参核查 import procedure
from 正转短段 import measure
from 运动测矩 import restored,test as verify
import 末段判读,独立核实,放行边界,inspect,numpy as np

def identify(v):
    s=read(BASE.parent/v/'统一登记.json')
    from 配置核对 import model_rules
    assert model_rules(s)
    assert all(sha(HERE/k)==h for k,h in s['generator'].items())
    return s

def reader(v):
    if identify(v).get('proof_measure')=='stroke_work':
        from 单次做功 import observer
        return observer()
    return measure

def process(L,z,v,t,op):
    check=procedure(末段判读.check,compute=reader(v))
    instrument=procedure(独立核实.instrument,check=check)
    procedure(独立核实.process,instrument=instrument)(L,z,v,t,op)

def diagnostic(v):
    profile=identify(v)
    method=放行边界.diagnostic
    text=inspect.getsource(method)
    mark='            val,i,h=crest(a[:,3]-zero)'
    assert text.count(mark)==1
    text=text.replace(mark,"""            info=restored(a,zero)
            val=info['peak']
            h=info['window']['end']+1 if info['window']else None
            i=h-12 if h is not None else None""")
    if identify(v).get('allocation')=='limited_share':
        earlier="    assert 'tripod::min3(mean)-band)/.120' in (model/'finish/continuous.cpp').read_text()"
        assert text.count(earlier)==1
        new="""    srcfile=model/'finish/continuous.cpp'
    assert sha(srcfile)==locked_source
    law=srcfile.read_text()
    assert 'const double weak=tripod::min3(mean)-band;' in law
    assert 'if(weak<=0.)return 0.;' in law
    assert 'const double spread=std::min(available,2.*(available-largest));' in law
    assert 'return tripod::mu*(.001*tripod::radius)*spread/.120;' in law"""
        text=text.replace(earlier,new)
        token="        assert abs(weak-float(q['balanced_capacity']))"
        assert text.count(token)==1
        text=text.replace(token,"""        minimum=weak
        unit=(three-band)*(.45*.0236/.120)
        weak=float(min(unit.sum(),2*(unit.sum()-unit.max())))if min(unit)>0. else 0.
        fits=bool(min(unit)>0 and np.minimum(unit,.55/2).sum()>=.55)
        assert fits==(weak>=.55)
"""+token)
        text=text.replace('weak_capacity_Nm=weak','weak_capacity_Nm=minimum,allocated_Nm=weak')
    ns=dict(method.__globals__,observe=reader(v),restored=restored)
    ns['locked_source']=profile['controller_delta']['finish/continuous.cpp']
    exec(compile(text,'<motion-diagnostic>','exec'),ns)
    return ns['diagnostic']

def margins(u,v,t):
    procedure(放行边界.main,diagnostic=diagnostic(v))(u,v,t)
    rows=verify(u,v,t,True)
    d=BASE.parent/v/'地面'
    z=read(d/'整程'/(t+'.json'))
    p=read(d/'放行边界'/(t+'.json'))
    allowed={r['turn']:r for r in rows}
    for k in p['observed']:
        if not k['decision']:continue
        assert k['turn']in allowed
        entry=allowed[k['turn']]
        assert entry['actual_permission']and entry['condition']['peak']
        assert abs(max(g['peak_Nm']for g in k['peaks'])-entry['calculated']['peak'])<1.e-8
    sig=dict(base=sha(d/'整程'/(t+'.json')),measure=sha(OUT/'通道复核'/v/(t+'.json')),limits=sha(d/'放行边界'/(t+'.json')),
             method=sha(Path(__file__)),one_law=True,source=z['receipt']['trial_manifest'])
    write(d/'测矩渠道'/(t+'.json'),sig)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='margin':margins(Path(sys.argv[2]).resolve(),*sys.argv[3:5])
    else:process(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:6])
