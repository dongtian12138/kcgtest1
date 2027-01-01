"""Save an optional, UNGRADED continuation point immediately after a
loaded turn. The official program does not contain these hooks. No
controller information after the chosen boundary may be consulted."""
from 指令 import once
def instrument(c):
    k='    for(int j=at;j<count;j++){\n        if(j>until&&!release.passed)return;'
    extra='''    // J35_BOUNDARY_IO: keep the existing seal, servo, material,
    // wrist-digitizer and RNG records; retain the actual control history
    // from immediately before the hold. No future measurements or actions.
    auto exchange=[&](const std::string& path,bool load,int nth){
        Station cache(path,load);cache.expect(0x43504331);cache.expect(nth);
        cache.fields(shoulder,planned_extent,approach_window,pulse_window,
            reserve_guard,early_brake,extra_settle,provisional,transition,
            touch.wrist,touch.positive,touch.falling,touch.useful,touch.lost,
            moving_estimate,views,positive_gap,retained,reversed_sectors,
            repeat_backoff,reverse_next,reverse_done,loaded_drag,abort_clear);
        cache.expect(0x43504332);
    };
    if(at>0 && table[at*COL]==0. && table[(at-1)*COL]==6.){
        exchange(std::string(source)+".ctrl",true,at);
        if(release.station!=at-1)throw std::runtime_error("hold context");
    }
'''+k+'''
        if(j>at && j>0 && table[j*COL]==0. && table[(j-1)*COL]==6. &&
           release.station==j-1 && shoulder==j-1 && !reg.active){
            const auto prefix=std::string(log)+".rest_"+std::to_string(j);
            Station(prefix,false).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
            exchange(prefix+".ctrl",false,j);
        }'''
    if 'double support_from=0.'in c:
        extra=extra.replace('touch.wrist,touch.positive','touch.wrist,touch.positive,touch.support_from,touch.span_max,touch.last_roll,touch.sampled_roll')
    if 'probe_ticks=0' in c:
        extra=extra.replace('touch.wrist,touch.positive','touch.probe_ticks,touch.wrist,touch.positive')
    if 'tripod::V eccentricity{};'in c:
        extra=extra.replace('touch.wrist,touch.positive','touch.eccentricity,touch.wrist,touch.positive')
    if 'double origin=0.,usable_angle='in c:
        extra=extra.replace('touch.wrist,touch.positive','touch.origin,touch.usable_angle,touch.best_margin,touch.continuous,touch.trail,touch.sum_margin,touch.wrist,touch.positive')
    if 'bool axial_relief=false;' in c:
        # Only these bounded continuations add a latch to the saved state.
        # They must always resume from the identical pilot program.
        extra=once(extra,'cache.fields(shoulder,','cache.fields(axial_relief,advance_lift,shoulder,')
    return once(c,k,extra)

def recovery_point(c):
    # Snapshot a cleared, open, recovery-specific rim search so that
    # candidates changing the destination can start at the same placement.
    k='    for(int j=at;j<count;j++){\n        if(j>until&&!release.passed)return;'
    return once(c,k,'''    if(at>0 && table[at*COL]==12. && reg.off_crown){
        exchange(std::string(source)+".ctrl",true,at);
    }
'''+k+'''
        if(j>at && table[j*COL]==12. && reg.off_crown && !reg.active){
            const auto prefix=std::string(log)+".recover_"+std::to_string(j);
            Station(prefix,false).visit(j,p,memory,a,sensor,wrist,out,daq,bridge,release,clamp,motion);
            exchange(prefix+".ctrl",false,j);
        }''')
