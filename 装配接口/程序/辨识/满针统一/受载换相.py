"""Early, local intervention with the same hand, torque test and limits.
The angle-acquisition and proof decisions must not use this predictor."""
from 指令 import once
def trial(s,mode):
    # The existing outer 'flat && support' tests already require confirmed
    # motion and an upper-band operating grip. The measured rim origin has
    # a full end-play of uncertainty. Test the actual load transfer when
    # the corresponding height intervals overlap.
    base='mark.advance>=14.605-7.85'
    assert s.count(base)==2
    if mode in ('overlap_shear','overlap_both'):
        s=once(s,'if('+base+')\n                        transfer_room',
             'if(mark.advance+2.*article::half>=compression)\n                        transfer_room')
    if mode in ('overlap_palm','overlap_both'):
        s=once(s,base+'){\n                        // The observed excess',
             'mark.advance+2.*article::half>=compression){\n                        // The observed excess')
    return s

def regrip(s):
    # clamp.begin() resets the load observer for this turn. The previous
    # loaded grasp is still stored at this boundary. A high-band drive with
    # a complete reaction window is independent of the initial rim height.
    s=once(s,'        const bool reindex=mode==6 && motion.n>=24 && history.forward &&',
       '''        const bool repeated_support=clamp.enabled && clamp.high.n>=24;
        const bool reindex=mode==6 && motion.n>=24 && history.forward &&''')
    # Preserve both the unmodified height condition and the existing swing,
    # speed, release, force and event limits. No pressure reference carries
    # over into a new proof. The only output is the timing of redistribution.
    return once(s,'''                    // A rim observation, latched while open for
                    // this whole stroke. Do not infer compression from
                    // accumulated wrist degrees or unobserved shell depth.
                    if(mark.advance>=14.605-7.85)''',
       '''                    // Either the rim measurement has reached the seal
                    // band, or this is a further drive on measured support.
                    // Slow down only on actual measured load transfer.
                    if(mark.advance>=compression || repeated_support)''')

def return_control(s,mode):
    # Use the same observable event for wrist motion, differential
    # unloading and (in the second diagnostic) closing-pressure scheduling.
    s=regrip(s)
    if mode in ('support_pair','support_effort'):
        s=once(s,'                       mark.advance>=14.605-7.85){',
                '                       (mark.advance>=compression || repeated_support)){')
    if mode in ('support_effort','support_grip'):
        s=once(s,'''        tripod::recontact=reindex && mark.count>=2. && !mark.reject &&
            std::min(measured,measured-mark.increment)>=compression+trial.quant;''',
        '''        tripod::recontact=mark.count>=2. && !mark.reject &&
            ((reindex && std::min(measured,measured-mark.increment)>=compression+trial.quant) ||
             (repeated_support && measured<compression));''')
    return s
