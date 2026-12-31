"""Prospective planar grasp-space control. One wrist screw can address
three pad velocities. Command projection only. Preserve the independent
tripod supervisor and all qualification/observation code."""
from 指令 import once
def allocate(s,how):
    # Components of velocity are resolved along the three nominal contact
    # tangents. For a 120 degree hand the inverse has a closed form:
    # R*w=mean(v_i), Vxy=-(2/3) sum(v_i*t_i). Limited travel keeps the
    # closure actuators inside the working neighborhood of this inverse.
    where='            double drive_fraction=1.;'
    s=once(s,where,where+'''
            tripod::V centre_rate{};
            bool allocating=false;''')
    k=s.index('                    fraction=std::clamp((26.2-tripod::max3(reg.model.risk))')
    h=s.index('                    removed+=',k)
    action='''                    const double test_rate=1.875*transfer_j::stroke/transfer_j::move_s;
                    const double pace=std::max(0.,requested_rate*scale_time);
                    const double want=std::min(test_rate,pace);
                    const auto& est=reg.model;
                    const double goal=fixture_reference/(3.*tripod::radius*.001);
                    tripod::V v{};
                    for(int k=0;k<3;++k){
                        // Walk the pad with a traction deficit to the next facet.
                        // At the force envelope a loaded pad comes to rest.
                        const double room=std::clamp((tripod::limit-est.risk[k])/(tripod::limit-26.2),0.,1.);
                        const double shear=std::clamp((goal+3.*reference.sm/(tripod::radius*.001)-est.side[k])/goal,0.,1.);
                        v[k]=want*room*shear;
                    }
                    fraction=pace>0.?tripod::avg(v)/pace:0.;
                    allocating=true;
                    for(int k=0;k<3;++k)
                        centre_rate=tripod::sum(centre_rate,tripod::scale(-2./3.*rad*tripod::radius*v[k],tripod::t[k]));
                    centre_rate=tripod::apply(tripod::rot(sensor.q),
                                tripod::apply(tripod::rot(channel.offset),centre_rate,true));
                    drive_fraction=scale_time*std::min(1.,fraction*std::max(1.,pace/test_rate));
'''
    if how=='carry':
        action=action.replace('v[k]=want*room*shear;','v[k]=want*room;')
    s=s[:k]+action+s[h:]
    key='                    const double speed=actual-a.goal[k]+2.*track+.45*shear;'
    s=once(s,key,'''                    // Leaky position anchor. No force-driven positive
                    // winding of the side waypoints between grips.
                    const double aim=centre_rate[k]+tripod::bound(track,.4)*.35
                           +2.*(track-tripod::bound(track,.6));
                    const double speed=actual-a.goal[k]+(allocating?aim:2.*track+.45*shear);''')
    return s

def cruise(s):
    # Set a single rate scale for the loaded drive and its existing proof.
    # Reserve the proof arc even if the servo is unable to keep up. The
    # 26.2 N squeeze envelope and 30/34 N supervisor act independently.
    k='        if(mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){'
    s=once(s,k,'''        std::array<double,COL> paced{};
        if(mode==6 && flat && r[2]>0.){
            const double pace=1.875*transfer_j::stroke/transfer_j::move_s;
            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],(r[2]-last_unload[10])/pace+transfer_j::move_s);
            r=paced.data();N=std::lround(r[1]/dt);
        }
'''+k)
    s=once(s,'        bool building=support;','''        bool building=support;
        tripod::fresh_proof=flat && support;''')
    i=s.index('                    fraction=std::clamp((26.2-tripod::max3(reg.model.risk))')
    e=s.index('                    removed+=',i)
    s=s[:i]+'''                    // Use the measured velocity scale of the proof. The
                    // first pressure loop returns to its constant holding
                    // reference, independent of measured resistance.
                    const double test_rate=1.875*transfer_j::stroke/transfer_j::move_s;
                    const double room=std::clamp((tripod::limit-tripod::max3(reg.model.risk))/
                                               (tripod::limit-26.2),0.,1.);
                    fraction=room*std::min(1.,test_rate/std::max(.001,requested_rate));
                    drive_fraction=scale_time*room;
'''+s[e:]
    return s

def sustain(s):
    # When the measured resistance supports continuing, the actual
    # command arc (not the unthrottled planner time) determines braking.
    # Always preserve the complete unload reserve and cable sector.
    s=cruise(s)
    k='        double brake_start=-1.;'
    s=once(s,k,k+'''
        constexpr double transport=1.875*transfer_j::stroke/transfer_j::move_s;
        bool carrying=false;
        double carry_until=0.;''')
    k='                const bool reserve=envelope>=r[2]-last_unload[10];'
    s=once(s,k,'''                bool reserve=envelope>=r[2]-last_unload[10];
                if(support && flat && channel.valid && reserve && brake_start<0. &&
                   !carrying && jam<.10 && !reg.active && !bridge.bad &&
                   clamp.high.n>=24 && clamp.high.torque>service() &&
                   tripod::min3(bridge.smooth)>bridge.band()){
                    // A loaded turn can use the original positive sector.
                    // The shortened pulse duration alone cannot say when
                    // the useful motion has ended. Use the current encoder
                    // for the J7 reserve and the observed jacket direction.
                    const auto* arm=p.servo.m;
                    const double* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                    const double motor=rotation+(soft[13]-p.servo.enc->qpos[6])/rad-4.;
                    const double sweep_limit=table[j*COL+2];
                    const double edge=steering[0]==2.?.5*sweep_limit:28.;
                    const double cable=(start[5]-channel.center)/rad+edge;
                    // An unrestricted window can accommodate the planned
                    // forward sweep plus its independent test. At an
                    // occluded exit the original sector is the upper bound.
                    const double wanted=sweep_limit+(steering[0]==1.?last_unload[10]:0.);
                    const double extent=std::min({motor,cable,wanted});
                    const double left=extent-rotation-last_unload[10];
                    if(left>transport*brake_time){
                        planned_extent=extent;carrying=true;
                        carry_until=moving+left/transport+transfer_j::move_s;
                        N=i+2+int(std::ceil((carry_until-moving+brake_time)/dt));
                    }
                }
                if(carrying)reserve=attained() || moving>=carry_until ||
                    rotation+transport*(.5*brake_time+2.*dt)>=planned_extent-last_unload[10];''')
    s=once(s,'(jam>=.10 || reserve) && moving+brake_time<r[1])brake_start=moving;',
          '(jam>=.10 || reserve) && (carrying || moving+brake_time<r[1]))brake_start=moving;')
    s=once(s,'                double speed=requested_rate*scale_time*fraction;', '''                double speed=requested_rate*scale_time*fraction;
                if(carrying){
                    speed=transport*drive_fraction;
                    ramp=(rotation+dt*speed)/r[2];
                }''')
    return s
