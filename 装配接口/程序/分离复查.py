"""Create an isolated supplemental model with exact local separation.
The original B4 input and the 20 micrometre abort remain available for control.
"""
from pathlib import Path
import sys,os,shutil,argparse,json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from 构建副本 import swap,read,sha
def create(source,target):
    a=source.resolve(strict=True);b=target.resolve()
    assert not b.exists()and not b.is_relative_to(a)
    meta=read(a/'model_provenance.json');assert meta['metal_sliding']['corrector_iterations']==64
    assert not any(k in meta for k in ('separation','checked_lookup'))
    assert shutil.disk_usage(b.parent).free>306*2**30
    shutil.copytree(a,b,ignore=shutil.ignore_patterns('*.pyc','*.so','*.log','MUJOCO_LOG.TXT','__pycache__'))
    f=b/'finish/plant.hpp';state=b/'finish/station.hpp';h=root/'模型/局部分离.hpp';i=root/'模型/分离接口.hpp'
    assert sha(f)==meta['diff']['finish/plant.hpp']['output']
    assert 'double penetration=.020;' in (b/'finish/surface.hpp').read_text()
    assert 'p.mesh.min_d<= -p.mesh.lookup_depth' in (b/'finish/continuous.cpp').read_text()
    assert 'unsigned int engaged_starts' in i.read_text()
    swap(f,'#include "surface.hpp"',h.read_text().replace('#pragma once\n',''))
    swap(f,'// Keep the two B4 reporting symbols. M2 retains its own 0.020 mm guard\n// in contact(), ahead of the independent B4 check. Neither is a command.',
        '// Preserve the initial lookup bound and the independent B4 limit. Verify deep motion geometrically.')
    s='    static constexpr double lookup_depth=.080;\n'
    swap(f,s,s+i.read_text())
    swap(f,'if(mesh.min_d < -mesh.penetration){','if(mesh.min_d < -mesh.penetration && !mesh.confirmed){')
    swap(f,'    void metal_rows(){', '''    double screw_arm[capacity]{};
    void metal_rows(){''')
    swap(f,'\n            const bool flank=kind[i]==THREAD;', '''
            const bool flank=kind[i]==THREAD;
            if(flank && screw_arm[i]!=0.)normal_pitch(m,d,z,screw_arm[i]);''')
    ref='           add(THREAD,ring_id,to3(nut_frame.map(c.p)),to3(nut_frame.rot(c.n)),c.d,mu,mesh.skin,thread_time_s);'
    swap(f,ref,ref+'\n           screw_arm[d->ncon-1]=mesh.pitch(c);')
    ref='            row.group[type].add(r,force,.001*w[0],c.dist);'
    swap(f,ref,ref+'''
            if(type==THREAD && screw_arm[k]!=0.){
                auto z=map3(socket_inv.r,v3(c.frame));
                row.group[type].moment=plus(row.group[type].moment,scale(s*w[0]*screw_arm[k],z));
            }''')
    normal=root/'模型/力矩投影.hpp'
    swap(f,'struct Plant {',normal.read_text()+'struct Plant {')
    # Preserve the original checkpoint representation whenever no start
    # is in the fallback. Tag any active mask for exact continuation.
    s='        expect(0x454e4401);'
    swap(state,s,s+'''
        if(loading)p.mesh.engaged_starts=0;
        if(loading?stream.rdbuf()->sgetc()!=EOF:p.mesh.engaged_starts!=0){
            expect(0x4A333501);
            fields(p.mesh.engaged_starts);
            if(p.mesh.engaged_starts>511)throw std::runtime_error("invalid active start mask");
        }''')
    # An additional egress only. No read of this channel anywhere in the policy.
    swap(f,'    std::ofstream metal_log;','    std::ofstream metal_log,patch_log;')
    s='        double rec[12]{d->time'
    swap(f,s,'''        for(int j=0;j<mesh.reports;j++){
            if(!patch_log.is_open()){
                patch_log.exceptions(std::ios::badbit|std::ios::failbit);
                patch_log.open(std::string(directory)+"/separation.f64",std::ios::binary);
            }
            const auto& p=mesh.frame;const auto& v=mesh.events[j];const auto& c=v.force;
            const double row[]={d->time,double(v.a),double(v.b),double(v.branches),double(v.planes),
               double(v.triangles),double(v.removed),v.error,v.twist,v.chord,v.zspan,
               mesh.original_min,mesh.min_d,c.d<0.?-c.d:0.,c.n.x,c.n.y,c.n.z,c.p.x,c.p.y,c.p.z,
               p.x.x,p.x.y,p.x.z,p.y.x,p.y.y,p.y.z,p.z.x,p.z.y,p.z.z,p.p.x,p.p.y,p.p.z,v.pitch};
            patch_log.write(reinterpret_cast<const char*>(row),sizeof(row));
        }
'''+s)
    for name in ('finish/plant.hpp','finish/station.hpp'):
        if name in meta['diff']:meta['diff'][name]['output']=sha(b/name)
        else:meta['diff'][name]=dict(original=sha(a/name),output=sha(b/name))
    for q in b.rglob('*'):
        if not q.is_file():continue
        rel=q.relative_to(b)
        if str(rel)not in ('model_provenance.json','finish/plant.hpp','finish/station.hpp'):assert sha(q)==sha(a/rel)
    meta['separation']=dict(lookup_um=20,outer_search_um=80,guard='resolved compact patches only',
        inactive_equivalence=True,base=sha(a/'model_provenance.json'),algorithm=sha(h),interface=sha(i),
        script=sha(Path(__file__)),work=sha(normal),supplement=True)
    (b/'model_provenance.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    print(b.name,meta['separation']['algorithm'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('target',type=Path)
    c=p.parse_args();create(c.source,c.target)
