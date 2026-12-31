"""Apply one angular envelope through the approach and probe. A new
position is commanded only after the measurements show an unloaded hand."""
from 支点 import *
from 续到撤手 import once
def bounded(cam,s):
    # Saturation of the requested probe is a reason to open normally,
    # not to treat the command as a measurement of success.
    s=once(s,'    LoadTest approach_window{},pulse_window{};', '''    LoadTest approach_window{},pulse_window{};
    double planned_extent=0.;''')
    s=once(s,'        if(mode==6 && r[2]>0. && flat && clamp.challenge.active){',
             '''        if(mode==6 && r[2]>0. && flat && clamp.challenge.active &&
           !clamp.challenge.violation && clamp.challenge.moving.n==180 &&
           clamp.challenge.moving.m>3.*reference.sm){''')
    s=once(s,'            approach_window={};pulse_window={};',
             '            approach_window={};pulse_window={};planned_extent=r[2];')
    s=once(s,'''            const auto* plan=table+COL*release.station;
            const double room=plan[2]-out[COL*release.station+16];''',
             '''            const double room=planned_extent-out[COL*release.station+16];''')
    s=once(s,'required_J,moving_Nm,reference_Nm','required_J,moving_Nm,reference_Nm,extent_deg,approach_n,challenge_n')
    s=once(s,"<<','<<proof.moving.m<<','<<service()<<'\\n';",
        "<<','<<proof.moving.m<<','<<service()<<','<<planned_extent<<','<<approach_window.n<<','<<pulse_window.n<<'\\n';")
    # Keep ordinary traction misses separate from a hand that cannot be
    # confirmed clear. Never initiate a new grasp with unknown unloading.
    s=once(s,'            const bool ok=valid && robust && work && attained();',
         '''            if(!reg.active && (!u.quiet || !u.stable || bridge.bad || proof.violation))denied=true;
            const bool ok=valid && robust && work && attained();''')
    # Supply a quarter second for slow view planning before the open
    # wrist move. The camera itself is acquired 0.5 s before the vote.
    s=once(s,'using ViewFn=int(*)(const double*,double);','using ViewFn=int(*)(const double*,double,int,double);')
    s=once(s,'i+1==std::lround(r[1]/dt) && !reg.active && !bridge.bad',
             'i+1==std::lround((r[1]-.25)/dt) && !reg.active && !bridge.bad')
    s=once(s,'const int aim=choose_view(d->qpos,start[5]-channel.center);',
             'const int aim=choose_view(d->qpos,start[5]-channel.center,j,d->time);')
    cam=once(cam,'selector=ct.CFUNCTYPE(ct.c_int,tp,ct.c_double)','selector=ct.CFUNCTYPE(ct.c_int,tp,ct.c_double,ct.c_int,ct.c_double)')
    cam=once(cam,'    def plan(a,delta):','''    # Warm only the kinematic camera resources before the real-time path.
    proof.model()
    from twin.camera import robot_arm,digits
    robot_arm();digits()
    def plan(a,delta,op,clock):
        started=time.perf_counter()''')
    cam=once(cam,'dict(encoded=enc.tolist(),change_rad=delta,selection=selection,stay=stay,mid=mid)',
             'dict(action=op,clock=clock,cost_s=time.perf_counter()-started,encoded=enc.tolist(),change_rad=delta,selection=selection,stay=stay,mid=mid)')
    return cam,s
