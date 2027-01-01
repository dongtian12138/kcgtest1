"""Run original and proposed contact queries on identical transforms.
No simulated position is advanced, no control actions are synthesized."""
from 进度 import *
from 同面见证 import revision,digest
from 承载位置 import load,mj
from 接触扇区 import get
import tempfile
def terminal(v,t):
    p,_,o=paths(v,t)
    assert not read(o/'求解中止.json')['complete']
    last=raw(p/'finish/trajectory.csv.poses',31)[-2:]
    m=mj.MjModel.from_binary_path(str(p/'start/live.mjb'));z=mj.MjData(m);load(m,z,p)
    for q in last:
        z.qpos[:]=q[1:];mj.mj_kinematics(m,z)
        a=z.body('socket');b=z.body('ring');R=b.xmat.reshape(3,3)
        yield np.r_[(a.xmat.reshape(3,3).T@R).ravel(),R.T@(a.xpos-b.xpos)]
def build(root,inc,text,name,packet):
    part=text[text.index('#include "surface.hpp"'):text.index('#include "axis_filter.hpp"')]
    cpp=part+r'''
#include <iostream>
#include <iomanip>
int main(int argc,char** argv){
    using namespace threaded;
    std::cout<<std::setprecision(17);
    Scene s;s.init(argv[1]);Xform t;
    int i=0;
    while(std::cin.read((char*)&t,sizeof t)){
        s.scan(t);
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            envelope::Search e;e.radius=.080;
            bool found=e.solve(s,a,b);
            if(!e.intersecting)continue;
            int status=0; Point point;
            if(!found)status=1;
            else if(e.max_radius>2.-2.*std::cos(M_PI/12.) || e.zspan>7.62/6.)status=2;
            else if(e.best2>=1.e-22){
                try{point=e.response(s);}catch(const std::exception& err){
                   if(std::string(err.what())!="unresolved physical witness")throw;
                   status=3;
                }
                if(!status && e.twist_residual>1.e-6)status=4;
            }
            std::cout<<i<<" "<<a<<" "<<b<<" "<<status<<" "<<e.intersecting<<" "<<e.best2<<" "
                     <<e.best.x<<" "<<e.best.y<<" "<<e.best.z<<" "<<e.width<<" "<<e.zspan<<" "
                     <<e.p_error<<" "<<e.twist_residual<<" "<<e.used<<" "<<point.d<<" "
                     <<point.p.x<<" "<<point.p.y<<" "<<point.p.z<<" "<<point.n.x<<" "
                     <<point.n.y<<" "<<point.n.z<<" "<<point.h.a<<" "<<point.h.b<<" "<<e.signed_arm<<"\n";
        }
        ++i;
    }
}
'''
    prog=root/(name+'.cpp');app=root/name;prog.write_text(cpp)
    sp.run(['g++','-march=native','-O3','-ffp-contract=off','-std=c++17','-I'+str(inc),prog,'-o',app],check=True)
    data=sp.check_output([app,inc/'socket.bin'],input=packet.tobytes())
    return np.fromstring(data.decode(),sep=' ').reshape(-1,24)
def trial():
    v='P73';t='C_L15';ref=published(v)/'finish';orig=(ref/'plant.hpp').read_text()
    target=revision(orig)
    witness=O/v/'记录'/t/'spanning_axis-见证测量.json'
    a=read(witness);assert a['mesh']==sha(ref/'socket.bin')
    direct=a['transforms']
    source=D/v/'试段/spanning_axis/C_L15_13_18/记录/separation.f64'
    rows=get(v,source,33)
    uniq=np.unique(rows[:,0],return_index=True)[1]
    selection=uniq[np.linspace(0,len(uniq)-1,96,dtype=int)]
    packet=np.array([*direct,*terminal('P72','C_L07'),*terminal('P73','C_L15'),*rows[selection,20:32]],'<f8')
    with tempfile.TemporaryDirectory(dir=D/v)as tmp:
        x=build(Path(tmp),ref,orig,'old',packet)
        y=build(Path(tmp),ref,target,'new',packet)
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    delta=np.any(x.view('u8')!=y.view('u8'),axis=1)
    assert np.array_equal(x[delta,:3],np.array([[1.,1.,1.]]))
    assert x[delta,3].item()==3 and y[delta,3].item()==0 and y[delta,11].item()<=1e-6
    assert np.array_equal(x[:,4:11].view('u8'),y[:,4:11].view('u8'))
    assert (y[y[:,0]==3,3]==2).any() and (y[y[:,0]==5,3]==1).any()
    assert y[delta,13].item()==1 and y[delta,12].item()<=1e-6
    z=y[delta][0];assert abs(np.linalg.norm(z[18:21])-1)<1e-12
    assert np.linalg.norm(z[6:9]+z[14]*z[18:21])<1e-12
    e=dict(integrated=False,source=sha(Path(__file__)),proposal=sha(Path(__file__).with_name('同面见证.py')),
        reference=digest(orig),candidate=digest(target),witness=sha(witness),mesh=sha(ref/'socket.bin'),
        transforms=len(packet),chosen=selection.tolist(),packet=hashlib.sha256(packet.tobytes()).hexdigest(),
        checked=len(x),unchanged=int(np.count_nonzero(~delta)),point_was_mm=x[delta,11].item(),
        point_now_mm=z[11],twist=z[12],position_mm=z[15:18].tolist(),normal=z[18:21].tolist(),
        translation_mm=float(math.sqrt(z[5])),facets=z[21:23].astype(int).tolist(),
        angular_refusal_remains=True,radius_refusal_remains=True,identical_translations=True,
        old=hashlib.sha256(x.tobytes()).hexdigest(),new=hashlib.sha256(y.tobytes()).hexdigest())
    write(O/v/'同面见证检具.json',e)
    print(len(packet),len(x),e['unchanged'],e['point_was_mm'],e['point_now_mm'],e['twist'],z[21:23])
if __name__=='__main__':assert __debug__;trial()
