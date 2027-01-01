"""Regulate the norm of the 2D non-radial contact estimate at the same
nominal delay as the normal estimate. This modifies actuation alone. The
separate risk accumulator, trips, observations and acceptance stay frozen.
No additional on-plant outputs or controller state fields are required.
"""
from 指令 import once
def match(s):
    k='        e.measure(x,gap);'
    s=once(s,k,'''        const V prior_y=e.side,prior_z=e.axial;
'''+k)
    k='        const bool turn=x.mode==6;'
    s=once(s,k,k+'''
        // Both non-radial components come from the 45 ms wrist history.
        // Match the scalar shear response to the 9 ms radial lead before
        // deciding how much stored closure to relinquish on this packet.
        const bool rolling=turn && x.close && flat_finish;
        if(rolling && !first){
            V slope{};
            for(int k=0;k<3;k++){
                const double shear=std::hypot(e.side[k],e.axial[k]);
                const double old_shear=std::hypot(prior_y[k],prior_z[k]);
                slope[k]=(.045-.009)*(shear-old_shear)/dt;
            }
            advance_z=lowpass(advance_z,slope,.009);
        }''')
    t='''                    if(probing){
                        const double z=e.axial[k],q=z+advance_z[k];
                        const double fast3=std::sqrt(std::max(0.,e.risk[k]*e.risk[k]+q*q-z*z));
                        if(fast3>allowance)v=std::min(v,-.02*(fast3-allowance));
                    }'''
    return once(s,t,'''                    if(probing || rolling){
                        const double z=rolling?std::hypot(e.side[k],e.axial[k]):e.axial[k];
                        const double q=z+advance_z[k];
                        const double fast3=std::sqrt(std::max(0.,e.risk[k]*e.risk[k]+q*q-z*z));
                        if(fast3>(rolling?limit:allowance))v=std::min(v,-.02*(fast3-allowance));
                    }''')
