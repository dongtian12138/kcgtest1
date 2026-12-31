"""A scalar bound on rotary power, and an alternative constant grip
hypothesis. The installed protective supervisor still observes each packet."""
from 支点 import *
from 续到撤手 import once
def power(s):
    # At the design moment use the measurement stroke's peak rate.
    # One velocity law for the normal and verification approach.
    anchor='                    removed+=(1.-fraction)*std::max(0.,ramp-previous_ramp);'
    return once(s,anchor,'''                    const double test_rate=1.875*transfer_j::stroke/transfer_j::move_s;
                    const double P=last_unload[7]*.001*test_rate;
                    const double burden=std::abs(.001*f[5]-reference.ref_m);
                    const double demand=burden*std::abs(requested_rate)*scale_time;
                    if(demand>P)fraction=std::min(fraction,P/demand);
'''+anchor)
def fixed(s):
    # The plateau of a normal moving grasp is the original reference for a
    # fresh proof. Do not ratchet the squeeze upwards as breakaway rises.
    key='                if(x.proof&&x.age>2.5){'
    return once(s,key,'''                if(turn&&flat_finish)nominal=19.6;
'''+key)
def uniform(s):
    # Every terminal grip uses the same light verification target. A
    # reacquisition request is not a reason to increase grip pressure.
    return once(s,'tripod::fresh_proof=gap_deferred && verification>=0 && (j==verification || j==verification+2);',
                  'tripod::fresh_proof=false;')
def shorter(s):
    # Use the controller's earlier fast free stroke and one working stroke.
    # After the first genuinely resisted probe use 12 deg + the original
    # relief reserve. Rescale time for the same angular acceleration.
    key='        if(mode==6 || (mode==9 && j>0 && table[COL*(j-1)]==6)){'
    return once(s,key,'''        std::array<double,COL> working{};
        if(mode==6 && r[2]>0. && flat && clamp.challenge.active){
            const double extent=std::min(r[2],12.+last_unload[10]);
            std::copy_n(r,COL,working.begin());
            working[1]*=std::sqrt(extent/r[2]);working[2]=extent;
            r=working.data();N=std::lround(r[1]/dt);
        }
'''+key)
