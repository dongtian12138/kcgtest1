"""Alternative ways to sustain a shared tangential load. No changes
to model, tripping, reserve tests, terminal proof or force measurements."""
from 指令 import once
def cushion(s):
    # Use the ordinary approach envelope only to the extent that every pad
    # carries measurable load beyond the smooth-cone estimate. No increase
    # in closure target. A loss of leverage restores the early retreat.
    k='                    const double allowance=(x.late||flat_finish)?26.2:27.6;'
    return once(s,k,'''                    double shared=0.;
                    if(turn && braced && flat_finish){
                        double spare=1.e9;
                        for(int h=0;h<3;++h)
                            spare=std::min(spare,e.side[h]-mu*e.normal[h]);
                        shared=std::clamp(spare/(.55/(.003*radius)),0.,1.);
                    }
                    const double allowance=(x.late||flat_finish)?
                        26.2+(27.6-26.2)*shared:27.6;''')

def equalize(s):
    # Orthogonal control. Use the same two lateral velocity differences
    # in the wrist plane, while the palm spreads the opposite digits.
    from 切向分配 import balance
    return balance(s)
