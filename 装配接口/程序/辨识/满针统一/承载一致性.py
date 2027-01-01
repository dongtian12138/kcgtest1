"""Require a discrepancy between two instrument paths before applying
the special recontact response to a nominally compressed connector."""
from 指令 import once

def proposed(s):
    # Filtering, motion history and tactile position already exist. Do
    # not make an inference from a change smaller than the encoder alone.
    k='''        tripod::recontact=mark.count>=2. && !mark.reject &&
            ((reindex && std::min(measured,measured-mark.increment)>=compression+trial.quant) ||
             (repeated_support && measured<compression));'''
    return once(s,k,'''        // One unresolved height increment can be perfectly normal
        // near seating. Treat it as a loss of useful feed only if the
        // low-load height is ahead of independent rotation evidence.
        const double observed_limit=across::lead*(history.path+history.path_sd());
        const bool unconfirmed_feed=repeated_support && mark.count>=2. &&
                !mark.reject && mark.increment<=trial.quant &&
                mark.advance>observed_limit;
        tripod::recontact=unconfirmed_feed || (mark.count>=2. && !mark.reject &&
            ((reindex && std::min(measured,measured-mark.increment)>=compression+trial.quant) ||
             (repeated_support && measured<compression)));''')

def select(s):
    from 失载制动 import release,encoder_release,forward_start
    from 入口失步 import extend_turn
    from 测功随载 import budget,level_first
    from 腕矩先行 import project
    x=forward_start(encoder_release(release(extend_turn(s))))
    x=level_first(budget(project(proposed(x))))
    return once(x,'if(tripod::recontact && touch.useful && !touch.lost &&',
           'if(unconfirmed_feed && touch.useful && !touch.lost &&')

def whole_contact(s):
    """The travel estimate is a difference of two height readings,
    each quantized to half a tick either way. Require the discrepancy
    at the least advanced pad, not merely at the estimated centre."""
    s=select(s)
    return once(s,'''        const bool unconfirmed_feed=repeated_support && mark.count>=2. &&
                !mark.reject && mark.increment<=trial.quant &&
                mark.advance>observed_limit;''',
       '''        // The highest pad is the least advanced toward the socket.
        // Two differenced wrist height readings cost one bin in total.
        const double rim_offset=(tripod::max3(mark.cumulative)-
                                tripod::avg(mark.cumulative))/std::max(1.,mark.samples);
        const double rim_lower=measured-rim_offset-trial.quant;
        const bool unconfirmed_feed=repeated_support && mark.count>=2. &&
                mark.samples>=60. && !mark.reject && mark.increment<=trial.quant &&
                rim_lower>observed_limit;''')

def short_bearing(s):
    k='        const bool repeated_support=clamp.enabled && clamp.high.n>=24;'
    x=once(s,k,k+'''
        // Capture before motion.begin() clears the last observation.
        // A loaded turn shorter than the estimator's own slack has no
        // resolved drive at all. Retouch lightly on the next grip.
        const bool short_loading=motion.n>=24 && motion.loading>=0. &&
                                 motion.seen<=across::tooth;''')
    return once(x,'                rim_lower>observed_limit;',
        '                (short_loading || rim_lower>observed_limit);')
