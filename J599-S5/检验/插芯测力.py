"""同速推入、拔出，无旋合螺纹或止推负载。使用待检配置的三维接触求解代码。"""
from pathlib import Path
import sys,os,hashlib,ctypes as ct,subprocess as sp,tempfile,json,csv,argparse,numpy as np
from 装载 import read,bench,mj
root=Path(__file__).resolve().parents[1]
def once(s,a,b):
 if s.count(a)!=1:raise ValueError(a)
 return s.replace(a,b)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build(asset,w):
    w.mkdir(exist_ok=True)
    s=(asset/'finish/plant.hpp').read_text()
    decl=s[s.index('    Pose sock,'):s.index('    // Backward Euler')]
    add=s[s.index('    void add(Group g'):s.index('    // Numerical relaxation of the stiff metal')]
    prep=s[s.index('            for(int k=elastic_start;k<d->ncon;k++){'):s.index('        metal_slip();balanced_step()')]
    assert 'mj_fwdVelocity' in prep
    src='''#include "plant.hpp"
namespace mating {
struct CellGauge{
    mjModel *m; mjData *d;
    struct {double dt;} sys;
''' +decl+add+'''
    void measure(double D,double vel,double x,double y,double*o){
        // Jacobian for the actual axial motion and a kinematically fixed frame.
        mj_resetData(m,d);d->qpos[0]=-D;d->qvel[0]=-vel;
        mj_step1(m,d);
        first=d->ncon;
        if(first!=0)throw std::runtime_error("unexpected geometry");
        Pose p{R3{1.,0.,0.,0.,1.,0.,0.,0.,1.},V3{x,y,-D}};
        detail(p);
        if(d->ncon){
            mj_makeConstraint(m,d);
''' +prep+'''
        // Evaluate at zero acceleration, as in a constant speed test machine.
        if(d->nefc>0){
            std::vector<double> residual(d->nefc);
            mju_scl(residual.data(),d->efc_aref,-1.,d->nefc);
            mj_constraintUpdate(m,d,residual.data(),nullptr,0);
        }
        for(int i=0;i<d->ncon;i++){
            auto& c=d->contact[i];int k=kind[i];int j=c.efc_address;
            int a=k==CLIP?0:k==SEAL?1:k==BAND?2:3;
            if(j<0)throw std::runtime_error("unresolved row");
            double F[6]={};mj_contactForce(m,d,i,F);
            double elastic=-c.dist*spring[i]*.001;
            o[4*a]+=F[0]*.001;
            o[4*a+1]+=(F[0]*c.frame[2]+F[1]*c.frame[5]+F[2]*c.frame[8])*.001;
            o[4*a+2]+=elastic;
            o[4*a+3]+=elastic*c.frame[2];
        }
        o[16]=pack.wet;
        o[17]=pack.stats[bearing::CLIP].active;
        o[18]=pack.stats[bearing::SEAL].active;
        o[19]=.001*d->qfrc_constraint[0];
        o[20]=interface.outside_leaf;o[21]=interface.outside_shield;
    }
};
}
extern "C" int scan(mjModel*m,mjData*d,int n,double*input,double*output,char*err){
 try{
    auto rig=std::make_unique<mating::CellGauge>();
    rig->m=m;rig->d=d;rig->sys.dt=m->opt.timestep;
    rig->sock=research::Pose{research::R3{1.,0.,0.,0.,1.,0.,0.,0.,1.},research::V3{}};
    rig->socket_inv=rig->sock.inverse();rig->insert=15;
    rig->shell_id=mj_name2id(m,mjOBJ_GEOM,"wall0");rig->plug_id=mj_name2id(m,mjOBJ_GEOM,"pilot");
    for(int i=0;i<n;i++)rig->measure(input[4*i],input[4*i+1],input[4*i+2],input[4*i+3],output+22*i);
    return 0;
 }catch(const std::exception&e){std::snprintf(err,256,"%s",e.what());return -1;}
}'''
    if True:
        coupling=(asset/'physics/coupling.hpp').read_text()
        left=coupling.index('    void prepare_pressure(');right=coupling.index('    void solve(mjModel* m,mjData* d,bool compact',left)
        u=coupling[left:right].replace('const double support=normal_defect(i,increment);','const double support=0.;')
        u=once(u,'mj_fwdActuation(m,d);mj_fwdAcceleration(m,d);','mju_zero(d->qacc,m->nv);')
        u=once(u,'            mj_fwdConstraint(m,d);','            std::vector<double> qr(d->nefc);mju_scl(qr.data(),d->efc_aref,-1.,d->nefc);mj_constraintUpdate(m,d,qr.data(),nullptr,0);')
        src=once(src,'    void measure(double D', '    int thrust=0;\n'+u+'    void measure(double D')
        src=once(src,'        if(d->nefc>0){','        if(d->nefc>0){int steps=0;double err=0.;double axis[]={0.,0.,1.}; prepare_pressure(m,d,0,steps,err,kind.data(),CLIP,axis,BAND);if(err>1e-5)throw std::runtime_error("radial residual");')
    (w/'gauge.cpp').write_text('#define S5_CELL_STATION\n#include <memory>\n'+src)
    sdk=Path(mj.__file__).resolve().parent
    sp.run(['g++','-O3','-std=c++17','-march=native','-fPIC','-shared', '-fno-gnu-unique','-Wl,-Bsymbolic','-ffp-contract=off',w/'gauge.cpp',*['-I'+str(asset/k)for k in ('finish','physics','control')],'-I'+str(sdk/'include'),str(sdk/'libmujoco.so.3.3.7'),'-Wl,-rpath,'+str(sdk),'-o',w/'read.so'],check=True)
def test(key,w,dest):
    mdl=root/'装配'/key;build(mdl,w)
    fn=ct.CDLL(str(w/'read.so')).scan;fn.restype=ct.c_int;fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_char_p]
    m=bench(mdl,True);d=mj.MjData(m)
    path=root/'模型/力学'
    def table(f):return np.loadtxt(path/(f+'.csv'),skiprows=1,delimiter=',')
    lipname={'A':'empty','B':'socket','C':'populated','TE':'populated'}[key]
    pin=table('pin');lip=table('lip_'+lipname);band=table('shield');ring=table('seal_ring')
    pairs=read(mdl/'model_provenance.json')['metal_pairs']
    assert pairs==(128 if key in ('C','TE')else 0)
    D=np.unique(np.r_[np.arange(6.,15.0114,.01),pin[:,0],lip[:,0],ring[:,0],band[:,0],14.58912467,14.605,15.0114])
    assert abs(D[-1]-15.0114)<1.e-10
    def sample(f,v,x,y,depth):
        m.opt.timestep=1/f
        src=np.column_stack([depth,np.full(len(depth),v),np.full(len(depth),x),np.full(len(depth),y)])
        if v<0:src=src[::-1].copy()
        dst=np.zeros((len(src),22));err=ct.create_string_buffer(512)
        ret=fn(m._address,d._address,len(src),src.ctypes.data,dst.ctypes.data,err)
        if ret:raise ValueError((key,x,y,err.value))
        assert np.isfinite(dst).all()and not dst[:,20:].any()
        assert np.max(abs(dst[:,1:16:4].sum(1)-dst[:,19]))<1e-7
        assert np.min(dst[:,[0,4,8,12]])>=-1.e-9
        if v<0:dst=dst[::-1]
        return dst
    out=[];arr={};dest.mkdir(exist_ok=True,parents=True)
    for freq,velocity in [(7680,1.),(7680,-1.),(15360,1.)]:
        dst=sample(freq,velocity,0.,0.,D)
        def value(a,col):return np.interp(D,a[:,0],a[:,col],left=0.)
        pin_nominal=pairs*(value(pin,2)+(value(pin,5)if velocity>0 else -value(pin,6)))
        face=128*value(lip,1 if velocity>0 else 3)
        outer=value(ring,1)
        a=value(band,2);b=value(band,3)
        p=np.divide(b,a,out=np.zeros_like(b),where=a>1.e-10);u=read(root/'模型/spec.json')['mechanics']['mu_shield']*np.sign(velocity)
        shield=(b+u*a)/(1.-u*p)
        table_out=np.column_stack([D,dst[:,1],dst[:,5],dst[:,9],dst[:,13],dst[:,19],dst[:,16],pin_nominal,face,outer,shield])
        if freq==7680:arr[int(velocity)]=dst
        if freq==7680 and velocity==1:
            np.savetxt(dest/(key+'_插芯.csv'),table_out,fmt='%.12g',delimiter=',',comments='',header='D_mm,pin_N,seal_N,shield_N,bore_N,total_N,pairs,ref_pin_N,ref_face_N,ref_outer_N,ref_shield_N')
        peak=dst[:,1].argmax();j=np.argmax(abs(dst[:,1]-pin_nominal))
        a=dict(key=key,hz=freq,speed_mm_s=velocity,pin_peak_N=dst[peak,1],peak_mm=(D[peak]if pairs else None),pin_table_peak_N=pin_nominal.max(),pin_max_error_N=abs(dst[j,1]-pin_nominal[j]),max_bore_N=abs(dst[:,13]).max(),end_seal_N=dst[-1,5],seal_max_error_N=np.max(abs(dst[:,5]-face-outer)),end_clips=dst[-1,17],end_pairs=dst[-1,16],end_total_N=dst[-1,19],end_shield_N=dst[-1,9],end_pin_N=dst[-1,1],end_table_pin=pin_nominal[-1],end_table_annulus=outer[-1],end_table_lip=face[-1],end_table_shield=shield[-1],band_max_error_N=float(abs(dst[:,9]-shield).max()),max_equilibrium_residual_N=float(np.max(abs(dst[:,1:16:4].sum(1)-dst[:,19]))))
        out.append(a);print(key,freq,velocity,*(round(float(a[k]),6)for k in ('pin_peak_N','pin_max_error_N','end_pin_N','end_seal_N','end_shield_N','end_total_N','seal_max_error_N','band_max_error_N')),flush=True)
        # Isolation check on every depth. The tolerance includes the finite
        # grid interpolation of the annular compression table.
        if a['seal_max_error_N']>.1:raise ValueError(('seal table identity',key,a['seal_max_error_N']))
        assert abs(a['end_seal_N']-face[-1]-outer[-1])<1e-6
        # Isolation check on every depth. The tolerance includes the finite
        # grid interpolation of the annular compression table.
        if a['seal_max_error_N']>.1:raise ValueError(('seal table identity',key,a['seal_max_error_N']))
        assert abs(a['end_seal_N']-face[-1]-outer[-1])<1e-6
        assert int(dst[-1,16])==pairs
    work=dict(zip(['pin','seal','shield','bore','net'],np.trapz(arr[1][:,[1,5,9,13,19]]-arr[-1][:,[1,5,9,13,19]],D,axis=0)))
    assert min(work.values())>=-1.e-6,work
    offset=[]
    if pairs:
        grid=np.unique(np.r_[np.arange(10.,14.,.02),np.arange(11.62,12.24,.002),14.4,14.55,14.58912467,14.8,15.0114])
        for x,y in [(.04,0.),(.03,.03),(.08,0.)]:
            aa,bb=[sample(7680,v,x,y,grid)for v in (1.,-1.)]
            assert min(aa[:,1]-aa[:,3])>=-1e-6 and max(bb[:,1]-bb[:,3])<=1e-6
            w_pin=float(np.trapz(aa[:,1]-bb[:,1],grid))
            assert w_pin>0
            offset.append(dict(dx_mm=x,dy_mm=y,peak_N=max(aa[:,1]),pin_work_mJ=w_pin,hold_pin_N=aa[-1,1],hold_bore_N=aa[-1,13],max_contacted=max(aa[:,16])))
    q={'tests':out,'nominal_integrated_loop_work_mJ':work,'offset':offset,'sha256':{str(i.relative_to(root)):sha(i)for i in [Path(__file__),mdl/'physics/mate_tables.hpp',mdl/'physics/coupling.hpp',mdl/'finish/plant.hpp',mdl/'data/grasp.xml']}}
    (dest/(key+'_插芯.json')).write_text(json.dumps(q,indent=2,allow_nan=False,default=float)+'\n')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('需要 Python 断言')
    p=argparse.ArgumentParser();p.add_argument('keys',nargs='+',choices=['TE']if (root/'模型/te38999').exists()else ['A','B','C']);p.add_argument('--dest',type=Path,required=True)
    a=p.parse_args()
    for key in a.keys:
        with tempfile.TemporaryDirectory(prefix='contact_cell_')as td:test(key,Path(td),a.dest)
