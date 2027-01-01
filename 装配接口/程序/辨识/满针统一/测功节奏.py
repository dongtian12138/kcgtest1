"""Lead the nominal proof-pressure profile by its own causal filter time.
The wrist stroke, proof thresholds, arm, torque cap, and sensing are unchanged.
Use only the existing known profile. This is not future sensor information.
"""
from 指令 import once
def ahead(s):
    key='''                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){
                    const double u=std::clamp(age/transfer_j::move_s,0.,1.);'''
    return once(s,key,'''                if(mode==5 && test.active && held_pressure>0. && age<=transfer_j::duration){
                    // Request the same pressure in advance of the known speed
                    // profile, compensating the base filter in the supervisor.
                    const double u=std::clamp((age+.09)/transfer_j::move_s,0.,1.);''')

def pressure_lead(s):
    # Match the cascaded radial target and the low-speed pressure servo.
    # The nearest nominal combined lag is 90 ms + 95 ms. Keep the same
    # envelope, challenge, and unloaded entry and exit positions.
    s=ahead(s)
    return once(s,'(age+.09)/transfer_j::move_s','(age+.09+.095)/transfer_j::move_s')
