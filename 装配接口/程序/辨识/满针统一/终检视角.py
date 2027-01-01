"""An extra unloaded viewpoint across the measured cable centre.
No change to either measurement, coverage threshold, gap or clearance rule.
Only shadow predictions on the empty reference and encoders choose motion.
"""
from 指令 import once

def select(s):
    k='        bool center_open=false;'
    s=once(s,k,k+'\n        double view_target=channel.center;')
    s=once(s,'a.goal[5]=start[5]+smooth((age-r[1])/view_time)*(channel.center-start[5]);',
           'a.goal[5]=start[5]+smooth((age-r[1])/view_time)*(view_target-start[5]);')
    k='''                if(aim<0)throw std::runtime_error("unknown optical pose");
                center_open=aim==1;'''
    return once(s,k,'''                if(aim<0 || aim>2)throw std::runtime_error("unknown optical pose");
                center_open=aim!=0;
                if(aim==2){
                    // Mirror an open-hand angle within the original sector.
                    // Do not demand more roll than a regular transfer.
                    const auto* arm=p.servo.m;
                    const double* soft=arm->numeric_data+arm->numeric_adr[mj_name2id(arm,mjOBJ_NUMERIC,"soft_rad")];
                    const double offset=start[5]-channel.center;
                    const double sweep=std::abs(table[release.station*COL+2])*rad;
                    const double endpoint=p.servo.enc->qpos[6]+2.*offset;
                    if(2.*std::abs(offset)<=sweep && std::abs(offset)<=28.*rad &&
                       endpoint>=soft[12]+4.*rad && endpoint<=soft[13]-4.*rad)
                        view_target=channel.center-offset;
                }''')

def estimate(src):
    # Preserve the original position whenever its nominal view is adequate.
    # If the original planner already requests a move, compare the two
    # symmetric destinations, prioritizing sectors before raw pixel count.
    lam='        return (int(orig[0]<8 and mid>orig),orig,mid)'
    src=once(src,lam,'''        select=int(orig[0]<8 and mid>orig)
        other=sample(enc,2.*delta) if select else None
        if other is not None and other>mid:select=2
        return select,orig,mid,other''')
    src=once(src,'selection,stay,mid=choose(enc,delta)','selection,stay,mid,other=choose(enc,delta)')
    src=once(src,'selection=selection,stay=stay,mid=mid)','selection=selection,stay=stay,mid=mid,opposite=other)')
    # Account separately for rendering and processing without modifying
    # the acquisition or the pass/fail logic.
    src=once(src,'            evidence=assess(empty,imgs,CENTER,fit_rim,profile,signal)',
        '            acquired=time.perf_counter()\n            evidence=assess(empty,imgs,CENTER,fit_rim,profile,signal)')
    src=once(src,'cost_s=time_read),','cost_s=time_read,acquisition_s=acquired-start,processing_s=time.perf_counter()-acquired),')
    return src

def prepared(s):
    """Force lazy BVH construction during setup using a synthetic reference.
    This is an ordinary query on the pregrasp calibration and home joints.
    No image of the engaged tool, hand motion or RNG is requested.
    """
    k='    robot_arm();digits()'
    return once(s,k,k+'''
    before=time.perf_counter()
    choose(proof.encode(proof.model().qpos0[:21]),0.)
    startup=time.perf_counter()-before''').replace(
    'selection=selection,stay=stay,mid=mid,opposite=other)',
    'selection=selection,stay=stay,mid=mid,opposite=other,startup_s=startup)')
