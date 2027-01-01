"""Test the existing arm at a poorly progressing thread entrance.
The hardware limits, signed wrench, clock and contact implementation
are shared by the previews. No contact states are policy inputs."""
from 指令 import once
def shape(s,mode):
    key='        if(hanging){\n            constexpr double crest_rate=11.;'
    s=once(s,key,'''        // Successive rim measurements fail to resolve an axial
        // step even though the handoff is still within the end play.
        const bool uncertain_mesh=hanging && !following &&
                   mark.increment<=r[14] && !mark.reject;
'''+key)
    if mode in ('level_entry','light_level'):
        # A resultant on the rim can generate a moment about the wrist
        # without any new axis observation. Retain the arm axis, leaving
        # the actual side compliance and engagement motion in operation.
        s=once(s,'if(hanging&&!following&&!bridge.bad){','if(hanging&&!following&&!uncertain_mesh&&!bridge.bad){')
    if mode in ('light_entry','light_level'):
        k='''                if(hanging){
                    const double target=r[3]*smooth(age/1.5);'''
        s=once(s,k,'''                if(hanging){
                    const double touch_force=std::clamp(mark.quality,3.*reference.sf,r[3]);
                    const double target=(uncertain_mesh?touch_force:r[3])*smooth(age/1.5);''')
    return s

def extend_turn(s):
    # A positive low-load rim change below the confidence interval of
    # helical wrist travel suggests unused end play. Use the available
    # legal arc without breaking contact for an early regrasp. This can
    # change the command, never the observed engagement or final tests.
    k='''            std::copy_n(r,COL,paced.begin());
            paced[1]=std::max(r[1],1.875*r[2]/crest_rate);'''
    return once(s,k,'''            std::copy_n(r,COL,paced.begin());
            if(channel.valid && steering[0]==1. && mark.increment>r[14] &&
               mark.advance+trial.quant<history.lower() && !mark.reject &&
               !reg.active && !bridge.bad){
                const auto* arm=p.servo.m;
                const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double available=std::min(28.+(a.goal[5]-channel.center)/rad,
                                         (soft[13]-p.servo.enc->qpos[6])/rad-4.);
                if(available>r[2])paced[2]=available;
            }
            paced[1]=std::max(r[1]*paced[2]/r[2],1.875*paced[2]/crest_rate);''')
