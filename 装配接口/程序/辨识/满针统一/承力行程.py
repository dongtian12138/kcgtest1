"""One rule for both environments. Previous encoder sweep with no
corresponding credit from the existing independent motion observer is
a risk signal, not a measurement of slip. Never credit it as nut travel.
"""
from 指令 import once
def gate(src):
    # The already-serialized Flow belongs to the previous turn until this
    # action's motion.begin(). Recompute on every forward clutching action.
    k='        if(mode==6){grasp_pose=a.goal;recover=false;touch={};collar_visible=false;}'
    src=once(src,k,'''        // Three pads and eight repeating sectors form a 15-degree
        // opportunity to change the loaded face. Compare against unresolved
        // *wrist* travel, not physical ring motion. A full sector is a
        // pressure-selection scale, not a condition for successful assembly.
        constexpr double hand_sector=360./(3.*8.);
        const bool reindex=mode==6 && motion.n>=24 && history.forward &&
            motion.seen-std::max(0.,motion.loading)>=hand_sector+.20;
'''+k)
    src=once(src,'        tripod::recontact=mark.count>=2. && !mark.reject &&',
                 '        tripod::recontact=reindex && mark.count>=2. && !mark.reject &&')
    # The loaded proof has a dedicated squeeze envelope. Its discharge is
    # what must be linked to arm rise. Normal unqualified transfers retain
    # their existing unload toward the intermediate grip.
    src=once(src,'                        const double now=tau<rise?ramp(tau):',
                 '''                        const double now=held_pressure<=0.?amount*smooth(tau*4./(amount*1.2)):
                            tau<rise?ramp(tau):''')
    src=once(src,'                    const double allow=std::min(3.*tripod::tick,lift/78.03);',
                 '''                    const double allow=held_pressure>0.?
                        std::min(3.*tripod::tick,lift/78.03):3.*tripod::tick;''')
    return src
