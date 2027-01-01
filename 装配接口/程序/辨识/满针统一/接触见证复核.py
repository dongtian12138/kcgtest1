"""Read-only reproduction of a rejected surface contact on closed states.
Neither a new contact response nor a substitute step is applied to a plant."""
from 进度 import *
from 承载位置 import load,mj
from 接触扇区 import get
import tempfile
def inspect(v,t,mode,k):
    p,g,o=paths(v,t)
    case=D/v/'试段'/mode/f'{t}_13_{k}';d=case/'记录'
    evidence=O/v/'初握核对'/f'{mode}-{case.name}.json'
    r=read(evidence)
    assert not r['complete'] and r['reason']=='unresolved physical witness'
    poses=get(v,d/'trace.csv.poses',31)
    assert hashlib.sha256(poses).hexdigest()==r['prefix']['trace.csv.poses']['sha']
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));z=mj.MjData(m);load(m,z,p)
    frames=[]
    for q in poses[-2:]:
        z.qpos[:]=q[1:];mj.mj_kinematics(m,z)
        a=z.body('socket');b=z.body('ring');R=b.xmat.reshape(3,3)
        frames.append(np.r_[(a.xmat.reshape(3,3).T@R).ravel(),R.T@(a.xpos-b.xpos)])
    cpu=published(v)/'finish'
    h=(cmodel(v)/'finish/plant.hpp').read_text()
    c=h[h.index('#include "surface.hpp"'):h.index('#include "axis_filter.hpp"')]
    assert c in (cpu/'plant.hpp').read_text()
    assert 'if(p_error>1.e-6)throw std::runtime_error("unresolved physical witness");'in c
    program=c+r"""
#include <iostream>
#include <iomanip>
int main(int argc,char **argv){
 using namespace threaded;
 Scene s; s.init(argv[1]); Xform t;
 std::cout<<std::setprecision(17);
 int j=0;
 while(std::cin.read((char*)&t,sizeof(t))){
    s.scan(t);
    for(int a=0;a<3;a++)for(int b=0;b<3;b++){
        envelope::Search e;e.radius=.080;
        if(!e.solve(s,a,b) || !e.intersecting || e.best2<1.e-21)continue;
        int err=0;
        try{e.response(s);}catch(const std::exception& x){
            if(std::string(x.what())!="unresolved physical witness")throw;
            err=1;
        }
        int active=0,coincident=0,matched=0;
        double normal_error=1.e4,point_diameter=0.;
        std::vector<V> points;
        auto n=e.best*(1./std::sqrt(e.best2));
        double worst=e.p_error,still=0.;
        // A facet of a translation constraint is not by itself a
        // physical contact. Apply the same point-distance test to all
        // active facets at the accepted displacement.
        for(const auto& cell:e.zones){
            double gap=1.e9;
            for(int k=0;k<cell.m;k++)gap=std::min(gap,cell.plane[k].h-cell.plane[k].n.dot(e.best));
            still=std::max(still,gap);
            if(std::abs(gap)>1.e-9)continue;
            for(int k=0;k<cell.m;k++){
                const auto& f=cell.plane[k];if(std::abs(f.h-f.n.dot(e.best))>1.e-9)continue;
                active++;e.p_error=0.;V pos=e.position(s,f);
                if(e.p_error<=1.e-6){
                    coincident++;
                    const double delta=std::sqrt((f.n-n).norm2());
                    normal_error=std::min(normal_error,delta);
                    if(delta<=1.e-8){
                      matched++;
                      for(auto p:points)point_diameter=std::max(point_diameter,std::sqrt((p-pos).norm2()));
                      points.push_back(pos);
                    }
                }
            }
        }
        std::cout<<j<<" "<<a<<" "<<b<<" "<<err<<" "<<std::sqrt(e.best2)<<" "<<worst<<" "<<e.used<<" "
                 <<active<<" "<<coincident<<" "<<still<<" "<<e.zspan<<" "<<e.width<<" "<<e.intersecting<<" "<<normal_error<<" "<<matched<<" "<<point_diameter<<"\n";
    }
    ++j;
 }
}
"""
    with tempfile.TemporaryDirectory(dir=D/v)as work:
        src=Path(work)/'a.cpp';app=Path(work)/'fixture';src.write_text(program)
        sp.run(['g++','-O3','-march=native','-ffp-contract=off','-std=c++17','-I'+str(cpu),src,'-o',app],check=True)
        rep=sp.check_output([app,cpu/'socket.bin'],input=np.asarray(frames,dtype='<f8').tobytes())
    rows=np.fromstring(rep.decode(),sep=' ').reshape(-1,16)
    verdict=[]
    for j,a,b,err,distance,residual,used,active,good,still,span,width,count,ne,matched,diam in rows:
        data=dict(rejected_input=bool(j),socket=int(a),ring=int(b),witness_rejected=bool(err),norm_mm=distance,
               point_error_mm=residual,axes=int(used),active_planes=int(active),physically_coincident=int(good),
               residual_mm=still,span_mm=span,angle_deg=float(np.degrees(2.*np.arcsin(.5*width))),triangles=int(count),min_normal_error=ne,valid_single_plane=int(matched),diameter_mm=diam)
        print(int(j),int(a),int(b),bool(err),round(distance,7),residual,int(used),int(active),int(good),still,ne,matched,diam)
        verdict.append(data)
    assert all(not d['witness_rejected']for d in verdict if not d['rejected_input'])
    assert any(d['witness_rejected']for d in verdict if d['rejected_input'])
    write(o/(mode+'-见证测量.json'),dict(formal=False,source=sha(Path(__file__)),trial=sha(evidence),
           original_cpp=sha(cpu/'plant.hpp'),reader=hashlib.sha256(program.encode()).hexdigest(),mesh=sha(cpu/'socket.bin'),
           transforms=[x.tolist()for x in frames],cases=verdict,simulated_after_abort=0))
if __name__=='__main__':assert __debug__;inspect(*sys.argv[1:])
