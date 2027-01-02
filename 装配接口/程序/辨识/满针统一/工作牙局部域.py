"""Evaluate the existing geometric check at the *two already recorded*
poses bracketing a stopped time step. No extra dynamics, no patched solver
and no load inferred at the refused step. Compare with the stored report
for the last accepted pre-step transformation before reading the next one.
Repeat the published ModelScene to distinguish active contact pairs from
other shallow intersections. The earlier local-domain reader assumed every
intersection was also an active exact solve. No new integration step.
"""
from 进度 import *
from 承载位置 import load,mj
import tempfile
def audit(v,t):
    p,g,o=paths(v,t);e=read(o/'求解中止.json')
    outside_radius=e['message'].endswith('no separation inside B4 geometric search domain')
    assert not e['complete'] and (outside_radius or e['message'].endswith('distributed patch outside local separation test'))
    prod=cmodel(v)/'finish';cpu=published(v)/'finish'
    assert sha(cpu/'socket.bin')==sha(prod/'socket.bin')
    txt=(prod/'plant.hpp').read_text()
    h=txt[txt.index('#include "surface.hpp"'):txt.index('#include "axis_filter.hpp"')]
    assert h in (cpu/'plant.hpp').read_text()and 'if(exact.max_radius>2.-2.*std::cos(M_PI/12.) || exact.zspan>7.62/6.)'in txt
    engine=txt[txt.index("struct ModelScene :"):txt.index("    // At the intersection of two obstacle facets")]
    assert engine in (cpu/'plant.hpp').read_text()
    code=h+"\n"+engine+"\n"+"""
#include <iostream>
#include <iomanip>
int main(int argc,char**argv){
    using namespace threaded;
    Scene s; s.init(argv[1]); Xform q;
    ModelScene original;original.init(argv[1]);
    const unsigned initial=unsigned(std::stoi(argv[2]));
    std::cout<<std::setprecision(17);
    int frame=0;
    while(std::cin.read((char*)&q,sizeof q)){
        if(frame<2)original.engaged_starts=initial;
        std::string refusal;
        try{original.scan(q);}catch(const std::runtime_error& e){refusal=e.what();}
        if(frame<2){
            if(!refusal.empty())throw std::runtime_error("rejected previous pose");
            if(original.reports!=__builtin_popcount(initial))throw std::runtime_error("unmatched exact sets");
        }else if(refusal!=argv[3])throw std::runtime_error("rejection did not match");
        auto mask=frame<2?initial:original.engaged_starts;
        s.scan(q);
        for(int a=0;a<3;++a)for(int b=0;b<3;++b){
            envelope::Search e;e.radius=.080;
            bool ok=e.solve(s,a,b);
            if(!e.intersecting) continue;
            if(!(mask&(1u<<(3*a+b))))continue;
            std::cout<<frame<<" "<<a<<" "<<b<<" "<<e.intersecting<<" "
                     <<e.count<<" "<<ok<<" "<<e.width<<" "<<e.zspan<<" "
                     <<std::sqrt(e.best2)<<" "<<s.min_d<<"\x5cn";
        }
        ++frame;
    }
}
"""
    u=raw(p/'finish/trajectory.csv.poses',31);s=raw(g/'separation.f64',33)
    prev=s[s[:,0]==s[-1,0]]
    assert abs(float(u[-1,0]-prev[0,0]))<1.e-9 and len(u)==e['load_count']
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));d=mj.MjData(m);load(m,d,p)
    frames=[]
    for x in u[-2:]:
        d.qpos[:]=x[1:];mj.mj_kinematics(m,d)
        R=d.body('ring').xmat.reshape(3,3);S=d.body('socket')
        frames.append(np.r_[(S.xmat.reshape(3,3).T@R).ravel(),R.T@(S.xpos-d.body('ring').xpos)])
    err=float(np.abs(prev[:,20:32]-frames[0]).max());assert err<1.e-10
    # Replay the previous transformation using its original bytes too.
    poses=np.array([prev[0,20:32],*frames],'<f8')
    with tempfile.TemporaryDirectory(dir=D/v)as tmp:
        root=Path(tmp);source=root/'check.cpp';source.write_text(code)
        sp.run(['g++','-march=native','-O3','-ffp-contract=off','-std=c++17','-I'+str(cpu),source,'-o',root/'probe'],check=True)
        active=sum(1<<(int(row[1])*3+int(row[2]))for row in prev)
        out=sp.check_output([root/'probe',cpu/'socket.bin',str(active),e['message'].split('RuntimeError: ')[1]],input=poses.tobytes())
    values=np.fromstring(out.decode(),sep=' ').reshape(-1,10)
    reports=[]
    for i in range(3):
        rows=[]
        for k,a,b,n,c,ok,chord,width,move,minimum in values[values[:,0]==i]:
            if i<2:
                old,=prev[(prev[:,1]==a)&(prev[:,2]==b)]
                assert old[5]==n and abs(old[9]-chord)<1.e-8 and abs(old[10]-width)<1.e-8 and abs(old[13]-move)<1.e-8
            rows.append(dict(socket_start=int(a),nut_start=int(b),intersecting=int(n),branches=int(c),
                  translation_found=bool(ok),angular_extent_from_first_vertex_deg=float(np.degrees(2.*np.arcsin(.5*chord))),
                  axial_extent_mm=float(width),separating_translation_mm=(float(move) if ok else None),
                  excluded_under_mm=(None if ok else .080),surface_min_mm=float(minimum),
                  outside_angular=bool(chord**2>2.-2.*math.cos(math.pi/12.)),outside_axial=bool(width>7.62/6.)))
        reports.append(rows)
        print(i,[(r['socket_start'],r['nut_start'],r['intersecting'],round(r['angular_extent_from_first_vertex_deg'],6),round(r['axial_extent_mm'],4),round(r['separating_translation_mm'],7) if r['translation_found'] else 'no translation below 0.080 mm') for r in rows])
    assert all(len(d)==len(prev)for d in reports[:2])
    assert not any(r['outside_angular']or r['outside_axial']for r in reports[1])
    assert all(r['translation_found'] for r in reports[1])
    if outside_radius:
        assert any(not r['translation_found'] for r in reports[2])
    else:
        assert any(r['outside_angular']or r['outside_axial']for r in reports[2])
    write(o/'局部域复核.json',dict(scored=False,only_active_groups=True,repeat_model_scene=True,exact_pair_mask=active,caller=sha(Path(__file__)),contact_source=sha(prod/'plant.hpp'),
         cpu_geometry=sha(cpu/'surface.hpp'),reference=sha(o/'求解中止.json'),transform_error=err,mesh=sha(cpu/'socket.bin'),
         h_file=sha(g/'separation.f64'),geometry_only=True,after_stop_steps=0,angular_limit_deg=15.,
         width_limit_mm=7.62/6,search_limit_mm=.080,accepted=reports[0],from_archive=reports[1],rejected=reports[2]))
if __name__=='__main__':assert __debug__;audit(*sys.argv[1:])
