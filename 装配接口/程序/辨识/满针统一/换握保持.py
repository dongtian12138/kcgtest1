"""Fix a recovery-place write-after-write. One completed observation
emits exactly one decision. Preserve all protection and release logic."""
from 指令 import once

def committed(s):
    if 'const bool lead_observed='not in s:
        from 起扣柔顺 import acquired
        s=acquired(s)
    k='                const bool done=mark.sample(dt,age,sensor.q[2],finger_packet,bridge.smooth,bridge.raw,'
    s=once(s,k,'''                const bool settling=mark.phase==2.;
'''+k)
    i=s.index('                // Change the grip before the first stroke that can enter')
    j=s.index('                if(shoulder==j+3 && mark.phase==3.',i)
    s=s[:i]+'''                // Rim::sample has just latched one measurement. Never
                // promote a recovery placement in a later tick of this
                // same opening, even if the next turn could reach a seal.
                if(!settling && mark.phase==2. && !mark.reject){
                    if(reg.off_crown){
                        mark.high=0.;mark.chosen=tripod::barrel;
                        reg.off_crown=0.;
                    }else if(mark.bearing && !reverse_next && !reg.active &&
                             !bridge.bad && j+3<count && table[(j+3)*COL]==6. &&
                             table[(j+3)*COL+2]>0.){
                        const double lead=table[(j+3)*COL+2]*7.62/360.;
                        if(mark.high || mark.advance+lead>=14.605-7.85){
                            mark.high=1.;
                            loaded<<j<<','<<step<<','<<mark.advance<<','<<mark.increment<<','<<mark.dispersal
                                  <<','<<mark.chosen<<','<<27.8000<<std::endl;
                            shoulder=j+3;
                            mark.chosen=27.8000;
                        }
                    }
                }
'''+s[j:]
    # A protective response may increase mechanical reserve. It must not
    # place the next positive turn back at the free-spin speed.
    k='        if(mode==6 && flat && r[2]>0.){'
    return once(s,k,'''        if(mode==6 && r[2]>0. && reg.retrying && !mark.high &&
           mark.bearing && !flat && mark.chosen==tripod::barrel){
            const double slow=1.875*transfer_j::stroke/transfer_j::move_s;
            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],1.875*r[2]/slow);
            r=paced.data();N=std::lround(r[1]/dt);
        }
'''+k)

def exchange_roles(s):
    """Prefer a distinct, equivalent three-point configuration after a
    productive stroke. A 15-degree reindex exchanges the roles of digits
    on an eight-sector surface. The next loaded grasp must prove itself.
    The wrist and cable envelope remains the final constraint.
    """
    s=committed(s)
    return once(s,'''                        const double full=360./8.;
                        prefer=saved+full*std::floor((hi-saved)/full);''','''                        // The closest three-pad phase one role beyond
                        // the present hand. Its estimated texture is used
                        // only to seed the next *independent* force check.
                        prefer=saved+spacing*std::round((now+spacing-saved)/spacing);''')

def renewed(s):
    # After a trip the existing safe opening, rewind, unloaded reference
    # and reset must already have succeeded. Only then may the open hand
    # choose a new azimuth on the proven surface.
    s=committed(s)
    k='        if(mode==12)mark.begin(a.goal[2],a.digits);'
    s=once(s,k,'''        double renewal=0.,align_time=0.,settled_time=0.;
        if(mode==12 && j+3<count && table[COL*(j+3)]==6. && table[COL*(j+3)+2]>0. && reg.off_crown && !reg.active && reg.quiet>=20. &&
           !bridge.bad && reference.opened && mark.high && mark.bearing &&
           channel.valid && !reverse_next && tripod::max3(bridge.smooth)<.13 &&
           tripod::min3(bridge.smooth)>-.13){
            const auto* arm=p.servo.m;
            const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
            const double now=(a.goal[5]-channel.center)/rad,q=p.servo.enc->qpos[6];
            const double arc=table[COL*(j+3)+2];
            const double edge=steering[0]==2.?.5*arc:28.;
            const double hi=std::min(edge,now+(q-soft[12])/rad-4.);
            const double lo=std::max(-edge,now-(soft[13]-q)/rad+4.)+std::min(arc,12.+last_unload[10]);
            // Three possible roles of the fingers per octant.
            const double step_deg=360./(3.*8.);
            const double prior=(grasp_pose[5]-channel.center)/rad;
            for(double direction:{1.,-1.}){
                const double fresh=prior+direction*step_deg;
                if(fresh<lo || fresh>hi || std::abs(fresh-now)>step_deg)continue;
                renewal=(fresh-now)*rad;
                align_time=1.875*std::abs(fresh-now)/11.;
                settled_time=std::ceil((align_time+4.*.045)*p.sys.hz)/p.sys.hz;
                N+=int(std::lround(settled_time*p.sys.hz));
                break;
            }
        }
'''+k)
    k='            if(mode==12){\n                const bool settling=mark.phase==2.;'
    s=once(s,k,'''            if(mode==12 && age<=settled_time){
                if(!reg.active && !bridge.bad){
                    const double phase=align_time>0.?smooth(age/align_time):1.;
                    a.goal[5]=start[5]+phase*renewal;
                }
            }else if(mode==12){
                const double clock=age-settled_time;
                const bool settling=mark.phase==2.;''')
    s=once(s,'const bool done=mark.sample(dt,age,','const bool done=mark.sample(dt,clock,')
    s=once(s,'smooth((age-mark.timing)/1.25)','smooth((clock-mark.timing)/1.25)')
    k='                if(!settling && mark.phase==2. && !mark.reject){'
    return once(s,k,k+'''
                    if(settled_time>0. && !reg.active && !bridge.bad &&
                       std::abs(sensor.q[5]-(start[5]+renewal))<2.*rad)
                        reg.off_crown=0.;''')

def inner_land(s):
    # After transmission was lost within the positive sector, target the
    # textured side of the rear chamfer by half the measured total end play,
    # after the open fingers have registered a new height. A completed
    # regular stroke preserves the original placement. End-of-travel and
    # pressure checks apply normally; verify actual clearance offline.
    z='(27.8000+article::half)'
    s=once(s,'(mark.chosen==26.6||mark.chosen==27.8000)','(mark.chosen==26.6||mark.chosen==27.8000||mark.chosen=='+z+')')
    s=once(s,'(mark.chosen!=26.6 && mark.chosen!=27.8000)','(mark.chosen!=26.6 && mark.chosen!=27.8000 && mark.chosen!='+z+')')
    k='                            loaded<<j<<'
    s=once(s,k,'''                            const bool slipped=touch.useful && touch.lost && release.station>=0 &&
                              out[COL*release.station+16]<table[COL*release.station+2];
                            const double level=27.8+(slipped?article::half:0.);
'''+k)
    s=once(s,'<<27.8000<<std::endl;','<<level<<std::endl;')
    return once(s,'                            mark.chosen=27.8000;', '                            mark.chosen=level;')
