"""Plan the angular sector around the upcoming loaded drive. The same
measured clearance and encoder limits constrain every attempt. A re-grip
is never granted extra evidence on the basis of commanded travel."""
from 指令 import once
def sector(s):
    # A previously engaged high-purchase grip remains eligible for its
    # chosen start. Place the immediately preceding clear regrasp on the
    # measured edge only if the following interval can reach compression.
    k='        std::array<double,COL> rewind{};'
    s=once(s,k,'''        if(mode==3 && engaged && r[7]>0. && steering[0]==1. &&
           channel.valid && !reverse_next && !reg.active && !bridge.bad &&
           !mark.high && mark.bearing && !touch.useful && !reg.off_crown){
            // The measurement for the *new* grip is not yet available.
            // Predict up to two nominal strokes from the previous mark.
            const double lead=(7.62/360.)*r[7];
            if(mark.advance+2.*lead>=14.605-7.85){
                const auto* arm=p.servo.m;
                const auto* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                const double room=(p.servo.enc->qpos[6]-soft[12])/rad-4.;
                const double edge=std::min(28.,(a.goal[5]-channel.center)/rad+room);
                if(edge>0.)window_start=channel.center+edge*rad;
            }
        }
'''+k)
    s=once(s,'if(mode==3 && engaged && r[7]>0. && mark.high && touch.useful && channel.valid){',
              'if(mode==3 && engaged && r[7]>0. && mark.bearing && channel.valid){')
    s=once(s,'''                    const double wanted=sweep_limit+(steering[0]==1.?last_unload[10]:0.);
                    const double extent=std::min({motor,cable,wanted});''',
       '''                    // Never stop an observed power stroke merely
                    // because the old nominal movement was 28 degrees.
                    // The original short test and final unload retain
                    // their entire sector, including deceleration.
                    const double extent=steering[0]==1.?std::min(motor,cable):
                        std::min({motor,cable,sweep_limit});''')
    return s

def variant(mode,s):
    if mode=='sector':return sector(s)
    raise KeyError(mode)
