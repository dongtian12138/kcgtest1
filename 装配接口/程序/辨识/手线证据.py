"""When L's original per-link clearance bound is inconclusive, refine that
link using existing motion only. Account for the capsule approximation.
The original trial, votes and scores are immutable."""
from pathlib import Path
import sys,json
from 手线细查 import receipt
from 整程 import sha,read
def inspect(model,r,ev):
    h=read(r/'harness.json');a=read(r/'clearance.json');stamp=read(r/'input.json')
    verify=read(r/'manifest.json')
    for p in ['harness.json','clearance.json']:
        assert verify[p]==sha(r/p)
    for p in ['physics/search.hpp','physics/impulse.hpp']:
        assert sha(model/p)==stamp['source'][p]
    law=(model/'physics/search.hpp').read_text()
    assert 'const double u=std::min(index*.5,1.)'in law and 'u*u*(3.-2.*u)'in law and 'i+double(k)/split'in law
    assert '},32);'in (model/'physics/impulse.hpp').read_text()
    assert h['nodes']==33 and h['core_count']==32 and h['fan_radius_mm']==8.2 and h['radius_mm']==3.5
    # On each of the first 2 spans, each of the 32 subsegments has
    # Delta u = 1/64. The taper's dimensionless derivative is <= 1.5.
    delta=(h['fan_radius_mm']-h['radius_mm'])*1.5/64
    found=[]
    for link,x in a['hand_trace'].items():
        if x['lower_mm']>h['radius_mm']:continue
        p=ev/'手线细查'/(r.name+'_'+link+'.json')
        if not p.exists():receipt(model,r,ev,link)
        info=read(p)
        assert info['run']==sha(r/'manifest.json')and info['input']==sha(r/'input.json')
        assert info['code']==sha(Path(__file__).with_name('手线细查.py'))
        # Subtract the extra radius everywhere, which is conservative even
        # when the closest span is outside the fan.
        bound=info['lowest_bound_mm']-delta
        found.append(dict(link=link,original_mm=info['original_margin_mm'],posthoc_sha=sha(p),
           sampled_upper_mm=info['closest_observed_upper_mm'],discrete_lower_mm=info['lowest_bound_mm'],
           capsule_lower_mm=bound,positive=bound>0.,solver_record=info['solver'],unresolved=info['unresolved']))
    target=ev/'手线复核'/(r.name+'.json');target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(dict(name=r.name,script=sha(Path(__file__)),model=sha(model/'model_provenance.json'),
         result=sha(r/'result.json'),manifest=sha(r/'manifest.json'),source=verify['clearance.json'],capsule_additional_mm=delta,
         covered=found,scope='discrete integration states only; worst extra taper subcapsule radius applied to all segments',
         rescored=False),ensure_ascii=False,indent=1,allow_nan=False)+'\n')
    print(r.name,[(q['link'],round(q['capsule_lower_mm'],6),q['positive'])for q in found])
if __name__=='__main__':
    if not __debug__:raise SystemExit('checks are required')
    inspect(*[Path(x).resolve()for x in sys.argv[1:]])
