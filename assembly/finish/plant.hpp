// One state, one arm, three articulated fingers, body, captive ring and socket.
// Contacts here join the same implicit constrained step as jaws and guide keys.
#pragma once
#include "surface.hpp"
#include "axis_filter.hpp"
#include <cstdlib>
#include "transit.cpp"
#include "empty.hpp"
#include "wrist.hpp"
#include "insert_load.hpp"
namespace mating {
using namespace research;
using namespace held;
using threaded::V;
using threaded::Xform;
inline V3 to3(V v){return {v.x,v.y,v.z};}
inline V ve(V3 v){return {v[0],v[1],v[2]};}
inline Xform tf(const Pose& f){
    auto& r=f.r;return {{r[0],r[3],r[6]},{r[1],r[4],r[7]},{r[2],r[5],r[8]},ve(f.p)};
}
inline double dot3(V3 a,V3 b){return mju_dot3(a.data(),b.data());}
struct Meter {
    int n=0;
    double normal=0.,peak=0.,gap=1e6;
    V3 force{},moment{};
    void add(V3 p,V3 f,double load,double dist){
        normal+=load;peak=max(load,peak);force=plus(force,f);n++;
        gap=min(gap,dist);moment=plus(moment,cross(p,f));
    }
};
enum Group {ITEM,NUT,GUIDE,THREAD,STOP,BAND,SEAL,OTHER,PAWL,THRUST,BORE,CLIP,GROUPS};
struct Readout {
    Meter group[GROUPS];
    V3 body{},ring{},z{},r{};
    int unknown=0;
    const Meter& operator[](Group g)const{return group[g];}
};
// Keep the two B4 reporting symbols. M2 retains its own 0.020 mm guard
// in contact(), ahead of the independent B4 check. Neither is a command.
struct ModelScene : threaded::Scene {
    static constexpr double legacy_depth=.020;
    static constexpr double lookup_depth=.080;
};
struct Plant {
    separating::Cylinder filter;
    mjModel *m; mjData *d;
    Topology sys;
    Tether wire;
    Servo servo;
    Pose sock,socket_inv,body,ring,hand;
    int shell_id,ring_id,plug_id;
    int first=-1;coupling::Inside inside;
    // Capacity only. No contacts bypass the checks inside add().
    static constexpr size_t capacity=1280;
    std::array<int,capacity> kind;
    ModelScene mesh;
    // Optional write-only diagnostics, recorded outside all controllers.
    std::ofstream m2log;
    Readout row;
    double mu=.45;
    int insert=0,elastic_start=0;
    bearing::Profile interface;
    bearing::Pack pack;
    double spring[capacity]{},damper[capacity]{};
    std::array<std::array<uint64_t,2>,capacity> pins;
    int loaded=0;
    double pawl_error=0.;
    void detail(const Pose& rel){
        elastic_start=d->ncon;
        if(!insert)return;
        pack.reset();
        interface.contacts(rel,pack);
        pack.submit([&](bearing::Source s,V3 p,V3 n,double gap,double k,double c,std::array<uint64_t,2> mask){
            if(!(insert & (1<<int(s))))return;
            if(d->ncon>=int(kind.size()))throw std::runtime_error("too many contact groups");
            auto type=s==bearing::BAND?BAND:s==bearing::BORE?BORE:s==bearing::CLIP?CLIP:SEAL;
            pins[d->ncon]=mask;
            spring[d->ncon]=k;
            damper[d->ncon]=c;
            add(type,plug_id,sock.apply(p),map3(sock.r,n),gap,.45);
        });
    }
    void solve(){
        if(d->ncon!=first){
            mj_makeConstraint(m,d); inside.tune(m,d);
            for(int k=elastic_start;k<d->ncon;k++){
                auto& z=d->contact[k];int j=z.efc_address;
                if(j<0 || d->efc_type[j]!=mjCNSTR_CONTACT_ELLIPTIC)throw std::runtime_error("interface contact missing");
                // Quadrature weight of the condensed contact, relative to
                // an individual point. For coincident contacts with the same
                // normal and gap, the quadratic cost sum R*|f_i|^2 is exactly
                // R/weight * |sum f_i|^2. Separated positions are approximate.
                double weight=1.;
                if(kind[k]==CLIP)weight=spring[k]/interface.k_clip;
                if(kind[k]==SEAL)weight=spring[k]/(interface.k_seal/6.);
                if(!std::isfinite(weight)||weight<.99)throw std::runtime_error("invalid contact quadrature");
                const double rn=10000./weight,rt=.001/weight;
                for(int l=0;l<3;l++){
                    double r=l?rt:rn;
                    d->efc_R[j+l]=r; d->efc_D[j+l]=1./r;
                    auto* kb=d->efc_KBIP+4*(j+l);
                    kb[0]=l?0.:spring[k]*rn/kb[2];
                    kb[1]=l?1./sys.dt:damper[k]*rn;
                    d->efc_diagApprox[j+l]=r*kb[2]/(1.-kb[2]);
                }
                z.mu=z.friction[0]*std::sqrt(rt/rn);
            }
            mj_island(m,d);mj_transmission(m,d);mj_projectConstraint(m,d);mj_fwdVelocity(m,d);
        }
        mj_step2(m,d);
    }
    Plant(mjModel* model,mjData* live,mjModel* fk,mjData* dd,double* line,const char* asset):
        m(model),d(live),sys(model),wire(line),servo(fk,dd,live) {
        if(sys.hz%1920!=0||m->nq!=24||m->nv!=23||sys.ring<0)throw std::runtime_error("topology");
        mesh.init(asset);mesh.timed=true;
        if(const char* path=std::getenv("B4_M2_TRACE")){
            m2log.exceptions(std::ios::badbit|std::ios::failbit);
            m2log.open(path,std::ios::binary);
        }
        auto find=[&](const char* s){return mj_name2id(m,mjOBJ_GEOM,s);};
        shell_id=find("wall0");ring_id=find("nut_bound");plug_id=find("pilot");
        if(std::min({shell_id,ring_id,plug_id})<0)throw std::runtime_error("contacts");
        servo.bounds.enabled=false;servo.motor_rate=0.;
        mj_kinematics(m,d);
        sock=Pose::body(d,sys.shell);socket_inv=sock.inverse();
    }
    // Supply both tangent directions explicitly. The two geoms select the two
    // rigid bodies. Other collision geometry and collision masks are unaltered.
    void add(Group g,int geom,V3 p,V3 n,double gap,double friction,double margin=0.,
             double tc=.0016,double imp=.996,double width=.02){
        if(gap>margin)return;
        if(d->ncon>=int(kind.size()))throw std::runtime_error("contact workspace");
        kind[d->ncon]=int(g);
        mjContact c{};
        c.dist=gap;c.includemargin=margin;c.dim=3;c.efc_address=-1;
        c.geom1=c.geom[0]=shell_id;c.geom2=c.geom[1]=geom;
        c.flex[0]=c.flex[1]=c.elem[0]=c.elem[1]=c.vert[0]=c.vert[1]=-1;
        std::copy_n(p.data(),3,c.pos);
        std::copy_n(n.data(),3,c.frame);
        V3 axis=std::abs(n[2])<.85?V3{0.,0.,1.}:V3{1.,0.,0.};
        auto a=cross(axis,n);mju_normalize3(a.data());auto b=cross(n,a);
        std::copy_n(a.data(),3,c.frame+3);std::copy_n(b.data(),3,c.frame+6);
        c.friction[0]=c.friction[1]=friction;
        c.friction[2]=.01;c.friction[3]=c.friction[4]=.001;
        c.solimp[0]=imp;c.solimp[1]=max(.999,imp);c.solimp[2]=width;c.solimp[3]=.5;c.solimp[4]=2.;
        c.solref[0]=tc;c.solref[1]=1.;
        if(mj_addContact(m,d,&c))throw std::runtime_error("MuJoCo contact buffer full");
    }
    // Numerical relaxation of the stiff metal thread contact only.
    static constexpr double thread_time_s=.0004;
    // These are solver diagnostics. The physical model alone sees the mesh.
    int nthread=0,nsheet=0;
    double normal_error=0.;
    void contact(){
        auto A=tf(ring.inverse()*sock);
        mesh.scan(A);
        nthread=nsheet=0;normal_error=0.;
        const auto nut_frame=tf(ring);
        for(const auto& c:mesh.contacts)if(c.d<mesh.skin){
           ++nthread;nsheet+=c.h.kind==3;
           const double unit=std::abs(c.n.norm2()-1.);
           if(unit>=1.e-8||!std::isfinite(unit)||!std::isfinite(c.d)||!std::isfinite(c.p.norm2()))
               throw std::runtime_error("thread normal or location invalid");
           normal_error=std::max(normal_error,unit);
           add(THREAD,ring_id,to3(nut_frame.map(c.p)),to3(nut_frame.rot(c.n)),c.d,mu,mesh.skin,thread_time_s);
        }
        if(mesh.cross.orphan||mesh.cross.active!=mesh.cross.projected||mesh.cross.active!=mesh.cross.covered ||
           (mesh.cross.active && (!nthread || mesh.min_d>0.)))
            throw std::runtime_error("unresolved triangle crossing");
        if(mesh.min_d < -mesh.penetration){
            std::fprintf(stderr,"M2 pre-step t=%.15g min_d_mm=%.16g bound_mm=%.16g depth=%.16g play=%.16g spin=%.16g active=%d covered=%d filled=%d\n",
                d->time,mesh.min_d,mesh.penetration,-(socket_inv*body).p[2],d->qpos[22],d->qpos[23],
                mesh.cross.active,mesh.cross.covered,mesh.cross.filled);
            throw std::runtime_error("unresolved thread penetration");
        }
        // Stop face origins from the 32 opposed metal boxes on the 17.5 mm circle.
        const auto rel=socket_inv*body;
        if(rel.p[2]<-13.8){
          for(int i=0;i<32;i++){
            double a=i*M_PI/16.;
            auto p=rel.apply({17.5*std::cos(a),17.5*std::sin(a),0.});
            auto g=p[2]+14.60499966;
            p[2]-=.5*g;
            add(STOP,plug_id,sock.apply(p),map3(sock.r,{0.,0.,1.}),g,.26,0.);
          }
        }
    }
    void step(double supported=1.) {
        servo.read(d->qpos);
        gravity(servo,d,supported);
        mj_kinematics(m,d);
        body=Pose::body(d,sys.tool);ring=Pose::body(d,sys.ring);hand=Pose::body(d,sys.wrist);
        wire.apply(m,d,sys,body);
        if(filter.active)filter.update();
        const double before=d->time;
        mj_step1(m,d);
        first=d->ncon;
        inside.add(m,d);
        for(int i=inside.start;i<inside.thrust;i++)kind[i]=int(PAWL);
        for(int i=inside.thrust;i<inside.end;i++)kind[i]=int(THRUST);
        contact();
        detail(socket_inv*body);
        solve();
        if(std::abs(d->time-before-sys.dt)>1.e-8)throw std::runtime_error("physics restart");
        for(int j=0;j<mjNWARNING;j++)if(d->warning[j].number)throw std::runtime_error("physics warning");
        readout();
        if(m2log.is_open()){
            // All contacts are at the pre-integration pose, as in B4's ledger.
            double damping=0.;
            for(int k=inside.end;k<elastic_start;k++){
                if(kind[k]!=THREAD)continue;
                int j=d->contact[k].efc_address;
                if(j>=0){damping=d->efc_KBIP[4*j+1];break;}
            }
            const auto& c=mesh.cross;
            const double v[]={double(c.active),double(c.projected),double(c.covered),double(c.filled),
                double(nthread),double(nsheet),c.depth,normal_error,damping,row[THREAD].normal,
                row[STOP].normal,row[ITEM].normal,row[NUT].normal,double(loaded),row[SEAL].normal,
                double(d->ncon),-(socket_inv*body).p[2],mesh.min_d};
            m2log.write(reinterpret_cast<const char*>(v),sizeof(v));
        }
    }
    void readout(){
        row=Readout{};
        std::array<uint64_t,2> ids{};
        pawl_error=0.;
        for(int k=0;k<d->ncon;k++){
            auto& c=d->contact[k];
            double w[6]{};mj_contactForce(m,d,k,w);
            int a=c.geom[0],b=c.geom[1];
            if(a<0||b<0)throw std::runtime_error("unexpected contact type");
            int x=m->geom_bodyid[a],y=m->geom_bodyid[b];
            int f=max(sys.tip[a],sys.tip[b]);
            auto type=OTHER;
            double s=(y==sys.tool||y==sys.ring)?.001:-.001;
            if(k>=first)type=Group(kind[k]);
            else if(f>=0){
              bool nut=x==sys.ring||y==sys.ring;
              type=nut?NUT:ITEM;
              (nut?row.ring:row.body)[f]+=.001*w[0];
            }else if(x==sys.shell||y==sys.shell)type=GUIDE;
            else row.unknown++;
            if(type==CLIP&&w[0]>0.){
               ids[0]|=pins[k][0];ids[1]|=pins[k][1];
            }
            if(type==PAWL&&c.efc_address>=0){
                double want=std::max(0.,-50807.3828125*c.dist-d->efc_vel[c.efc_address]);
                pawl_error=std::max(pawl_error,.001*std::abs(w[0]-want));
            }
            V3 r=socket_inv.apply(v3(c.pos));
            R3 t;std::copy_n(c.frame,9,t.data());
            V3 force=scale(s,map3(socket_inv.r,map3(transpose(t),v3(w))));
            row.group[type].add(r,force,.001*w[0],c.dist);
        }
        loaded=__builtin_popcountll(ids[0])+__builtin_popcountll(ids[1]);
    }
};
}
