// Opposed touches on two axial sections of the guide. World poses,
// keyed features, contact identifiers and known alignment errors do not
// enter this class. All decisions can be regenerated from wrist packets.
#pragma once
#include "contact.hpp"
namespace connector {
struct Center {
    // M2 cylindrical pilot and the 45 degree entry chamfer, millimetres.
    static constexpr double R=17.83715,c=17.97050-R,b=.381;
    static constexpr double retract=.11, level=.075;
    static constexpr double rate_tau=.050;
    struct Edge {
        double location=0.,encoder=0.,reaction=0.,cross=0.,near_z=0.;
        bool found=false;
    } ends[2][2]{};
    struct Profile {
        double width[2]{},mid[2]{},slope=0.,offset=0.,angle=0.;
        int levels=0;
    } model[2]{};
    enum Motion{Settle,Out,Mid,Lower,Raise,Align};
    int axis=0,leg=0,layer=0;
    Motion state=Settle;
    Six start{},middle{},width{},target{};
    double d0=0.,depth=0.,time=0.,pause=.20,free_load=0.;
    double edge=0.,first_load=0.,plus=0.,plus_enc=0.;
    int base_count=0;
    double zfree=0.,level_z=0.;
    void begin(const Six& cmd,double d){
        *this=Center{};start=middle=target=cmd;depth=d;d0=d;
        zfree=level_z=cmd[2];
    }
    bool done()const{return axis==2;}
    void rest(double t){state=Settle;pause=t;free_load=0.;time=0.;base_count=0;}
    static double trim(double x,double m){return std::clamp(x,-m,m);}
    const char* advance(const Monitor& m,const NoiseFloor& noise,const Six& measured,
                        const Six& cmd,double d,Six& v){
        const int j=axis;
        const double dt=m.dt,speed=m.bounds.probe_rate;
        const double tracking=.5*.10+speed*(rate_tau+.05);
        if(std::abs(d-d0)>retract+.10+.05)return "LOST_DEPTH";
        if(m.axial()>m.bounds.probe_z && state!=Raise && state!=Align){
            // Reloading a shoulder before reaching the second level is
            // a censored observation. Back off before lateral motion.
            if(state==Mid && model[j].levels>0 && width[j]<=2.*c+tracking){
                // An opposed, encoder-resolved chord preceded renewed axial
                // support on the return leg. Unload in z only. Retain the
                // chord unless its depth reference is lost.
                v[2]=m.bounds.retreat;
                zfree=cmd[2]+v[2]*dt;
                return nullptr;
            }
            if(layer==1 && model[j].levels==1){
                target[j]=model[j].mid[0];state=Raise;time=0.;layer=0;
                model[j].slope=0.;model[j].offset=0.;
            }else return "RADIAL_LOAD";
        }
        auto centre=[&](double x){
            const double dx=x-cmd[j];
            v[j]=trim(dx/dt,speed);
            time=std::abs(dx)<=speed*dt && std::abs(measured[j]-x)<=.10+tracking?time+dt:0.;
            return time>=m.bounds.sense_time;
        };
        if(state==Settle){
            if(pause<.10){
                free_load+=(m.filtered[j]-free_load)/++base_count;
                free_load=trim(free_load,2.*noise.sd(j));
                edge=std::max(6.*noise.sd(j),1.5*m.bounds.probe_n);
            }
            if((pause-=dt)<=0.)state=Out;
            return nullptr;
        }
        if(state==Out){
            const int s=leg==0?1:-1;
            const double reaction=-s*(m.filtered[j]-free_load);
            if(time==0. && reaction>edge)first_load=cmd[j];
            // A trace without an opposed contact inside the lead-in is
            // not a chord. Neither the search direction nor angle is known.
            if(s*(cmd[j]-start[j])>b+c+tracking)return "UNSUPPORTED";
            time=reaction>edge?time+dt:0.;
            if(time<rate_tau){
                v[j]=s*speed*std::clamp(1.4-reaction/edge,.12,1.);
                return nullptr;
            }
            Edge& hit=ends[layer][leg];
            hit={first_load,measured[j],reaction,m.filtered[1-j],m.axial(),true};
            time=0.;
            if(!leg){
                plus=first_load;plus_enc=measured[j];leg=1;
                return nullptr;
            }
            Profile& p=model[j];
            const double w=plus-first_load;
            if(w<=0. || plus_enc-measured[j]<.10-1.e-8)return "UNRESOLVED";
            p.width[layer]=w;p.mid[layer]=.5*(plus+first_load);p.levels=layer+1;
            target[j]=p.mid[layer];width[j]=w;
            if(w>2.*(b+c)+2.*tracking)return "UNSUPPORTED";
            if(layer==1){
                // Straight sides hardly move when depth changes. A 45°
                // ramp retreats by approximately the imposed z stroke.
                // Interpolate between the midpoint (symmetric aperture)
                // and the cylinder-radius estimate on the stationary wall.
                const double dp=ends[0][0].location-ends[1][0].location;
                const double dn=ends[1][1].location-ends[0][1].location;
                p.slope=trim((dp-dn)/level,1.);
                const double oversize=std::max(0.,w-2.*c);
                p.offset=-.5*oversize*p.slope;
                p.angle=-p.offset/R;
                target[j]+=p.offset;
                target[4-j]=trim(cmd[4-j]+(j?-1.:1.)*p.angle,.85*deg);
            }
            state=Mid;return nullptr;
        }
        if(state==Mid){
            if(!centre(target[j]))return nullptr;
            time=0.;
            if(!layer && width[j]>2.*c+tracking){
                layer=1;leg=0;level_z=zfree-level;state=Lower;
            }else{state=Raise;level_z=zfree;}
            return nullptr;
        }
        if(state==Lower){
            v[2]=trim((level_z-cmd[2])/dt,m.bounds.retreat);
            if(std::abs(level_z-cmd[2])<=dt*m.bounds.retreat)rest(.20);
            return nullptr;
        }
        if(state==Raise){
            v[2]=trim((zfree-cmd[2])/dt,m.bounds.retreat);
            if(std::abs(zfree-cmd[2])<=dt*m.bounds.retreat){
                state=Align;time=0.;
            }
            return nullptr;
        }
        if(state==Align){
            double a=target[4-j]-cmd[4-j];
            v[4-j]=trim(a/dt,m.bounds.tilt_rate);
            if(!centre(target[j])||std::abs(a)>.5*dt*m.bounds.tilt_rate)return nullptr;
            const auto& fit=model[j];
            middle[j]=target[j];
            // A single broad aperture can be a flat shelf. Demand two
            // levels and measured contraction if outside the straight band.
            if(width[j]>2.*c+2.*tracking){
                if(fit.levels<2 || fit.width[0]-fit.width[1]<.5*level ||
                   width[j]>2.*c+b+tracking)return "UNRESOLVED";
            }
            ++axis;leg=0;layer=0;
            for(auto& side:ends)for(auto& e:side)e=Edge{};
            if(!done())rest(.18);
            return nullptr;
        }
        return "PROFILE_STATE";
    }
};
} // namespace connector
