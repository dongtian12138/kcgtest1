"""L mechanical model revision. Include the two annular bearing faces in
the existing non-dilatant Coulomb return. Keep the L controls byte-identical.
"""
from pathlib import Path
import os,sys,json,shutil,tempfile,argparse
from 整程 import sha,read
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'检索'))
from 原步核对 import instrument
def once(a,t,b):
    if a.count(t)!=1:raise ValueError((t,a.count(t)))
    return a.replace(t,b)

def sources(src,resolve,indexed):
    f=(src/'finish/plant.hpp').read_text()
    c=(src/'physics/coupling.hpp').read_text()
    assert '#define J35_RESOLVE_METAL' in f and 'append(m,d,core,ring,'in c
    if indexed:
        f=instrument(f).replace('#include "内壁.hpp"',(here/'检索/内壁.hpp').read_text())
    a=f.index('    void metal_slip(){')
    b=f.index('    #define J35_FINAL_BALANCE',a)
    h=f[a:b]
    assert h.count('inside.end')==3 and h.count('(kind[i]!=THREAD&&kind[i]!=STOP)')==2
    if resolve:
        # The four bearing points immediately precede thread and shoulder.
        # Include just this contiguous span; no hand, spring or tooth surface.
        method=h.replace('    void metal_slip(){','''    void prepare_pressure(mjModel* m,mjData* d,int elastic_start,
         int& last_iterations,double& last_miss_N)const{
        static thread_local std::vector<double> aref0,jac_acc;''')
        method=method.replace('inside.end','thrust').replace('(kind[i]!=THREAD&&kind[i]!=STOP)||','')
        assert 'inside.'not in method and 'kind['not in method
        first='if(z.dim!=3)continue;'
        assert method.count(first)==2
        method=method.replace(first,first+' // only the four bearing points and exterior metal contacts')
        method=method.replace('if(sum<1.e-4)break;', 'if(sum<1.e-5)break;')
        f=f[:a]+'''    void metal_slip(){
        for(int i=inside.end;i<elastic_start;++i)
            if(kind[i]!=THREAD&&kind[i]!=STOP)throw std::runtime_error("metal order");
        inside.prepare_pressure(m,d,elastic_start,last_iterations,last_miss_N);
    }
'''+f[b:]
        f=f.replace('    std::vector<double> aref0, jac_acc;','')
        # Polish also when the only active axial load is an internal bearing.
        a=f.index('    double projection_residual()');b=f.index('    void solve(bool compact)',a)
        assert f[a:b].count('inside.end')==3
        f=f[:a]+f[a:b].replace('inside.end','inside.thrust')+f[b:]
        c=once(c,'    void solve(mjModel* m,mjData* d,bool compact=false){',
           method+'''    void solve(mjModel* m,mjData* d,bool compact=false){''')
        c=once(c,'        mj_step2(m,d);','''        int iter=0;double residual=0.;
        prepare_pressure(m,d,end,iter,residual);
        mj_step2(m,d);''')
    c=once(c,'#include "robot.hpp"','#include <cstdio>\n#include <cstdlib>\n#include <string>\n#include <vector>\n#include "robot.hpp"')
    c=once(c,'namespace coupling {','namespace coupling {\n'+(here/'止推记录.hpp').read_text())
    c=once(c,'save_stretch(m,d);','save_stretch(m,d);record_bearing(m,d,thrust,end);')
    f=once(f,'inside.save_stretch(m,d);','inside.save_stretch(m,d);coupling::record_bearing(m,d,inside.thrust,inside.end);')
    return {'physics/coupling.hpp':c,'finish/plant.hpp':f}
def make(src,dst,resolve=True,indexed=True):
    if dst.exists()or dst.is_relative_to(src)or dst.is_relative_to(here):raise FileExistsError(dst)
    meta=read(src/'model_provenance.json')
    assert 'registered_L'in meta and not meta.get('axial_bearing')
    changes=sources(src,resolve,indexed)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent)as t:
        sub=Path(t)/'unit';shutil.copytree(src,sub,ignore=shutil.ignore_patterns('bin','__pycache__','*.log','*.pyc','*.so'))
        (sub/'bin').mkdir(exist_ok=True)
        for k,s in changes.items():
            assert meta['diff'][k]['output']==sha(src/k)
            (sub/k).write_text(s);meta['diff'][k]['output']=sha(sub/k)
        for k in (q for q in sub.rglob('*')if q.is_file()and str(q.relative_to(sub))not in changes):
            assert sha(k)==sha(src/k.relative_to(sub)),k
        meta['axial_bearing']=dict(source=sha(src/'model_provenance.json'),resolve=resolve,
            normal_stiffness_per_node_N_mm=40000.,tangential_stiffness_per_node_N_mm=14000.,
            unchanged_controls=True,probe=sha(here/'止推记录.hpp'),builder=sha(Path(__file__)),
            bounding_volume_index=sha(here/'检索/内壁.hpp')if indexed else None,
            index_builder=sha(here/'检索/原步核对.py')if indexed else None,
            changed=sorted(changes),sites=4)
        (sub/'model_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        sub.rename(dst)
    print(meta['target'],resolve,indexed,sha(dst/'model_provenance.json'),flush=True)
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--observe-only',action='store_true');p.add_argument('--original-search',action='store_true')
    a=p.parse_args();make(a.source.resolve(),a.output.resolve(),not a.observe_only,not a.original_search)
