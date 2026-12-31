"""Interstroke transfer with no resolved passive thrust. Keep contact
judging, original limits, relief and full end-of-assembly proof untouched."""
from 指令 import once

def unloading(s,mode):
    # A normal regrasp can be entered only from an actual positive turn,
    # previously sensed bearing, and the usual uncovered grip window.
    k='        const bool open_test='
    i=s.index(k)
    s=s[:i]+'''        const bool free_drive=engaged && mark.bearing && !flat &&
             !release.armed && release.station>=0 && !reverse_next &&
             table[COL*release.station+2]>0. && reference.opened &&
             std::abs(reference.ref_f)<3.*reference.sf && reference.maximum>service();
        const bool uncouple=free_drive && mode==5 && j==release.station+2;
        const bool parting=free_drive && mode==2 && j==release.station+3;
'''+s[i:]
    # Measure the interval since the last loaded application without a
    # scene flag or a hard-coded count of paid turns.
    if mode in ('keep_z','hold_turn'):
        k='                    const double v=std::clamp((f[2]-r[2])*r[3],-r[4],r[4]);'
        s=once(s,k,'''                    // Do not pull backward through the still loaded
                    // coupling. Retain emergency relief and the final test.
                    const double v=uncouple&&!test.active?0.:
                        std::clamp((f[2]-r[2])*r[3],-r[4],r[4]);''')
        k='                    if(stable>=.15&&age>=off+.25){m[0]=7.;stop=true;}'
        s=once(s,k,'''                    if(uncouple&&!test.active && age>=.25)stop=true;
'''+k)
    if mode in ('neutral','hold_turn','positive'):
        k='            // The joint servo adds a unit-rate position correction.'
        bias='0.' if mode!='positive' else 'last_unload[8]*std::max(0.,3000.*reference.sm+1000.*reference.ref_m-f[5])'
        s=once(s,k,'''            if((uncouple||parting) && !test.active && !reg.active &&
               !bridge.bad && channel.valid && tripod::min3(bridge.smooth)>bridge.band()){
                // Cancel only the reverse part of the unit-rate roll
                // feedback as contact relaxes. Stay inside the open-hand
                // corridor, the wrist soft range and the proof-speed cap.
                const auto* arm=p.servo.m;
                const auto* bounds=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double arc=steering[0]==2.?.5*table[COL*release.station+2]:28.;
                const double left=std::min((a.goal[5]-channel.center)/rad+arc,
                          (bounds[13]-p.servo.enc->qpos[6])/rad-4.);
                const double lag=(a.goal[5]-sensor.q[5])/rad;
                const double rate=std::clamp(lag+'''+bias+''',0.,transport);
                a.goal[5]-=rad*std::min(std::max(0.,left),dt*rate);
            }
'''+k)
    return s
