"""One wrist velocity command in three pad tangential coordinates.
V-side leverage is a geometric upper envelope, never an observation
of the active triangles or a torque/holding certificate."""
from 指令 import once
from 整段旋进 import swivel

def friction(s):
    s=swivel(s)
    k='            double drive_fraction=1.;'
    s=once(s,k,k+'''
            tripod::V grip_fraction={1.,1.,1.};
            double roll_rate=0.;''')
    k='''                    fraction=room*std::min(1.,test_rate/std::max(.001,requested_rate));
                    drive_fraction=scale_time*room;'''
    s=once(s,k,'''                    if(touch.useful && !touch.lost && !reg.active && !bridge.bad){
                        // A marginal force tilted past this envelope is not
                        // sustainable even on a nominal groove face. Remove
                        // local tangential velocity over one sensor band.
                        static const double a=.5*1.84*rad;
                        static const double flank=std::atan2(.355-24.*(1.-std::cos(a)),24.*std::sin(a));
                        static const double eta=std::sin(flank+std::atan(tripod::mu));
                        const double band=3.*reference.sm/(tripod::radius*.001);
                        for(int h=0;h<3;++h){
                            const double x=reg.model.normal[h],y=reg.model.side[h];
                            const double margin=eta*std::hypot(x,y)-y;
                            if(y>0. && band>0.)grip_fraction[h]=std::clamp(margin/band,0.,1.);
                        }
                    }
                    const double mean=tripod::avg(grip_fraction);
                    fraction=room*std::min(1.,test_rate/std::max(.001,requested_rate))*mean;
                    drive_fraction=scale_time*room*mean;''')
    k='                a.goal[5]=start[5]-rad*r[2]*ramp;'
    s=once(s,k,'                roll_rate=speed;\n'+k)
    k='                    const double speed=actual-a.goal[k]+2.*track+.45*shear;'
    s=once(s,k,'''                    double speed=actual-a.goal[k]+2.*track+.45*shear;
                    const double mean=tripod::avg(grip_fraction);
                    if(mean<1.){
                        tripod::V dv{};
                        if(mean>0.)for(int h=0;h<3;++h)
                            dv=tripod::sum(dv,tripod::scale(grip_fraction[h]/mean-1.,tripod::t[h]));
                        const auto v=tripod::apply(tripod::rot(sensor.q),
                             tripod::apply(tripod::rot(channel.offset),dv,true));
                        speed-=2.*tripod::radius*rad*roll_rate*v[k]/3.;
                    }''')
    k='                    const double change=velocity*tripod::dt;'
    return once(s,k,'''                    const int lead=velocity>0.?2:0;
                    const double change=velocity*tripod::dt*grip_fraction[lead];''')
