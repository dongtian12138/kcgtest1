"""A grip transition is not permission to release. The same prototype
uses observed rim travel under the original registration probe and the next
planned angular span. No fitted offsets, hidden pose, or case labels."""
from 公用 import *
from 指令 import once,trial
def anticipate(s):
    at='                if(mark.phase==2. && mark.high && mark.bearing && !reg.off_crown &&'
    return once(s,at,'''                // Change the grip before the first stroke that can enter
                // compression, using the registered coupling gauge. Do not
                // assert that this stroke will rotate, advance or seat.
                if(mark.phase==2. && !mark.reject && mark.bearing && !reg.off_crown &&
                   j+3<count && table[(j+3)*COL]==6. && !reverse_next &&
                   !reg.active && !bridge.bad && table[(j+3)*COL+2]>0.){
                    const double lead=table[(j+3)*COL+2]*7.62/360.;
                    if(mark.advance+lead>=14.605-7.85)mark.high=1.;
                }
'''+at)
def shape(mode,s):
    if mode=='look':return anticipate(s)
    if mode=='timed':return pace(anticipate(s))
    if mode=='torque':return torque_scale(anticipate(s))
    if mode=='narrow':return protected_path(anticipate(s))
    if mode=='reindex':return alternate(anticipate(s))
    if mode=='land':return land(s)
    if mode=='land_sweep':return alternate(land(s))
    if mode in ('tangency','balance'):return lateral(anticipate(s),mode)
    if mode=='rolling':return rolling(anticipate(s))
    if mode=='held_tangent':return lateral(protected_path(alternate(anticipate(s))),'tangency')
    if mode in ('walk','coast'):
        from 分力 import allocate
        return allocate(protected_path(alternate(anticipate(s))),'carry'if mode=='coast'else'walk')
    if mode=='clear':return lift(alternate(land(s)))
    if mode=='ride':
        from 分力 import cruise
        return cruise(rolling(protected_path(anticipate(s))))
    if mode=='tow':
        from 分力 import sustain
        return sustain(rolling(protected_path(anticipate(s))))
    if mode=='screw':
        from 分力 import screw
        return screw(rolling(protected_path(anticipate(s))))
    if mode=='track':
        from 分力 import transport
        return transport(rolling(protected_path(anticipate(s))))
    if mode=='inset':
        from 分力 import sustain
        return sustain(lift(alternate(land(s))))
    if mode=='recall':
        from 复位 import recall
        return recall(protected_path(anticipate(s)))
    if mode in ('passive','spring_hold','preload'):
        from 复位 import recall
        from 持握 import command
        return command(mode,recall(lift(land(s))))
    if mode=='continue_grip':
        from 持握 import complete_drive
        return complete_drive(shape('preload',s))
    if mode=='qualify':
        from 持握 import qualifying
        return qualifying(shape('continue_grip',s))
    if mode in ('measured','brake'):
        from 持握 import torque_brake
        return torque_brake(shape('qualify'if mode=='measured'else'continue_grip',s))
    if mode in ('discrete','damped'):
        from 持握 import discrete,bleed
        y=discrete(shape('measured',s))
        return y if mode=='discrete' else bleed(y)
    if mode=='retain':
        from 复位 import preserve
        return preserve(shape('discrete',s))
    if mode=='soft_stop':
        from 持握 import final_rate
        return final_rate(shape('retain',s))
    if mode=='light':
        from 持握 import light
        return light(shape('retain',s))
    if mode=='weakest':
        from 持握 import weakest
        return weakest(shape('light',s))
    if mode=='responsive':
        from 持握 import measured_support
        return measured_support(shape('light',s))
    if mode=='efficiency':
        from 持握 import efficiency
        return efficiency(shape('responsive',s))
    raise KeyError(mode)

def pace(s):
    k='        if(mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){'
    return once(s,k,'''        std::array<double,COL> slow{};
        if(mode==6 && flat && r[2]>0.){
            // Time the loaded stroke at the speed scale of the measured
            // proof. Leave its angle reserve and all force supervision active.
            const double test_rate=1.875*transfer_j::stroke/transfer_j::move_s;
            std::copy_n(r,COL,slow.begin());
            slow[1]=std::max(slow[1],slow[2]/test_rate);
            r=slow.data();
            N=std::lround(r[1]/dt);
        }
'''+k)
def torque_scale(s):
    return once(s,'                    const double P=last_unload[7]*.001*test_rate;',
          '                    const double P=fixture_reference*test_rate;')

def protected_path(s):
    # During upper-band registration the opening must not be carried
    # unchanged all the way to flange height. Use the same half-open
    # posture as the regular axial descent, using the profile schedule.
    site='                a.digits=mark.cmd;a.goal[2]=mark.goal;'
    return once(s,site,'''                if(shoulder==j+3 && mark.phase==3. && delivered &&
                    !reg.active && !bridge.bad && !mark.reject){
                    // Follow a continuous closing path while the tip is clear.
                    // No squeeze until normal feedback resumes on the grip.
                    const double u=smooth((age-mark.timing)/1.25);
                    const double* partial=table+COL*(count-8);
                    if(partial[0]!=7.)throw std::runtime_error("invalid clearance posture");
                    for(int k=0;k<3;++k)
                        mark.cmd[k]=tripod::Rim::free[k]+u*(partial[2+k]-tripod::Rim::free[k]);
                }
'''+site)

def alternate(s):
    # After a resisted but unconfirmed grip, vary only the open-hand
    # re-landing. Three possible origins tile the unused sector.
    k='            window_start=channel.center+sense*.5*r[7]*rad;'
    return once(s,k,k+'''
            const auto& test=clamp.challenge;
            if(sense>0. && mark.high && mark.bearing && test.active && !test.violation &&
               !reg.active && !bridge.bad && test.moving.n==180 && test.moving.m>3.*reference.sm){
                const double extent=std::min(r[7],12.+last_unload[10]);
                const double spare=r[7]-extent;
                if(spare>0.){
                    const double previous=(grasp_pose[5]-channel.center)/rad;
                    const double top=.5*r[7],left=top-spare,middle=.5*extent;
                    const double chosen=previous>.5*(top+middle)?middle:
                              (previous>.5*(middle+left)?left:top);
                    window_start=channel.center+rad*chosen;
                }
            }''')

def land(s,offset=1.2):
    # Calibrated tip-path change. Approach using the normal half-open
    # posture; after loading, keep that ordinary exit posture while the
    # wrist is still near the flange. A triggered guard always overrides.
    z=26.6+offset
    s=protected_path(anticipate(s))
    s=once(s,'mark.chosen==26.6)shoulder=at;',f'(mark.chosen==26.6||mark.chosen=={z:.4f}))shoulder=at;')
    s=once(s,'mark.chosen!=26.6 ||','(mark.chosen!=26.6 && mark.chosen!='+f'{z:.4f}) ||')
    s=once(s,'mark.chosen=26.6;',f'mark.chosen={z:.4f};')
    s=once(s,"<<','<<26.6<<std::endl;","<<','<<"+f"{z:.4f}<<std::endl;")
    k='                guards.write((const char*)&rcv,sizeof(rcv));'
    return once(s,k,'''                // Normal clearance trajectory only, never increase a
                // measured target or delay an active protective retreat.
                if(mode==5 && flat && mark.chosen>26.6 && !reg.active && !bridge.bad){
                    const auto* half=table+(count-8)*COL;
                    for(int k=0;k<3;++k){
                        const double floor=std::min(previous_command[k],half[2+k]);
                        if(load_report.act[k]<floor)load_report.act[k]=floor;
                    }
                }
'''+k)

def lateral(s,design):
    # Radial reactions (three load cells) and tangential reactions (wrist
    # after radial subtraction) are independent coordinates. Follow the
    # planar residual of only the selected component. Same position anchor,
    # limits and proportional gain. No applied angle from an offline source.
    k='''                for(int k=0;k<2;k++){
                    const double actual=reg.model.free_xy[k];
                    const double track=reg.anchor[k]+reg.adjust[k]-actual;
                    const double shear=f[k]-reg.model.rest[k];'''
    coord='reg.model.side[i]'if design=='tangency'else'reg.model.risk[i]'
    src='''                const bool steer=flat && (mode==6 || (test.active && age<=transfer_j::duration));
                tripod::V local{};
                for(int i=0;i<3;++i)local=tripod::sum(local,tripod::scale(COORD,tripod::t[i]));
                auto projected=tripod::apply(tripod::rot(sensor.q),
                     tripod::apply(tripod::rot(channel.offset),local,true));
                for(int k=0;k<2;k++){
                    const double actual=reg.model.free_xy[k];
                    const double track=reg.anchor[k]+reg.adjust[k]-actual;
                    const double shear=steer?projected[k]:f[k]-reg.model.rest[k];'''
    return once(s,k,src.replace('COORD',coord))

def rolling(s):
    # Reacquire at half the spacing between equivalent three-finger
    # positions (45 degree interrupted sectors under a 120 degree grasp).
    # Command an open-hand return only, with the existing reserve of J7.
    k='            window_start=channel.center+sense*.5*r[7]*rad;'
    return once(s,k,k+'''
            const auto& test=clamp.challenge;
            if(sense>0. && mark.high && mark.bearing && !reg.active && !bridge.bad &&
               test.active && !test.violation && test.moving.n==180 &&
               test.moving.m>3.*reference.sm){
                const auto* arm=p.servo.m;
                const double* limit=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double room=(p.servo.enc->qpos[6]-limit[12])/rad-4.;
                const double allow=steering[0]==2.?.5*r[7]:28.;
                const double right=std::min(allow,(a.goal[5]-channel.center)/rad+room);
                const double middle=.5*r[7],step=360./(2.*3.*8.);
                const double past=(grasp_pose[5]-channel.center)/rad;
                const double extent=std::min(r[7],12.+last_unload[10]);
                const double left=extent-middle;
                const double high=std::min(right,middle+step);
                const double low=std::max(left,middle-step);
                if(right>=middle)
                    window_start=channel.center+rad*(past<.5*(middle+high)?high:low);
                else if(right>=left)window_start=channel.center+rad*std::min(right,low);
            }''')

def lift(s):
    # A 120-degree power grasp is extended into the ridged zone. Compensate
    # its extra approach while the stored squeeze is being withdrawn. The
    # measured transfer, time allowed for quiet and release test are unaltered.
    # Camera is still taken at the usual raised level.
    k='        bool yielding=false;'
    s=once(s,k,k+'''
        double recede=0.;
        tripod::V aperture{};''')
    k='''                    for(int k:{2,5})a.goal[k]+=dt*(sensor.q[k]-a.goal[k]);'''
    s=once(s,k,k+'''
                    if(flat && mark.chosen>26.6){
                        // Prescribed unladen approach offset. Start the
                        // standard retraction as the fingers depressurize.
                        // Bound it by the peak of the programmed 4 mm lift.
                        const double amount=mark.chosen-26.6;
                        const double tau=(step-transition.trigger)*dt;
                        const double now=amount*smooth(tau*4./(amount*1.2));
                        a.goal[2]+=now-recede;
                        recede=now;
                    }''')
    k='''                        const double floor=std::min(previous_command[k],half[2+k]);'''
    s=once(s,k,'''                        if(transition.drain && step==transition.trigger)
                            aperture[k]=finger_packet[k]-3.*tripod::tick;
                        const double floor=std::min(previous_command[k],std::max(half[2+k],aperture[k]));''')
    return s
