// Simulation only. No plant state, contact tags, image, CAD or cable model.
// Relative target in mm and rad. +Z points out. Forces in N, moments in N mm.
#pragma once
#include "slide.hpp"
#include <string_view>
namespace connector {
struct Settings : Tuning {
    // Stable numbers in the log. Pressure and motion data are the only feedback.
    enum Test { Pressure = 4, TorqueReturn = 5, Wait = 9, FixedHeight = 10, Inset = 14 };
    int feel = Pressure;
    double arc = 9., reserve = 15., goal = 2.4, seconds = 150.; // task, degrees and mm
    double mm = .1, angle = .1 * deg, dt = 1. / 240.;           // delivered data
    // depart == 0 starts at -arc. +1 and -1 start at neutral and allow one reversal.
    int depart = 0;
    bool probe = true, turn = true; // ablations
    double speed_deg_s = .40;
    double image_x = 0., image_y = 0.; // estimated lateral command only
    bool valid() const {
        return std::hypot(image_x, image_y) <= 1.7 && std::abs(depart) <= 1 && turn && probe &&
               ((feel == TorqueReturn && depart != 0) || (feel == Inset && depart == 0) || feel == Pressure ||
                feel == Wait || feel == FixedHeight) &&
               (axis_shift_deg==0. || (depart!=0 && axis_shift_deg<=arc-.5)) &&
               arc >= .5 && arc <= 180 && reserve >= .5 && reserve <= 181 && goal>=2. && goal<=7.85 &&
               seconds >= 2. && seconds <= 3600. && dt == 1. / 240. && mm == .1 &&
               std::abs(angle - .1 * deg) < 1.e-15 && speed_deg_s>0. && std::isfinite(speed_deg_s) && finite() && seek_n>0. && brake_deg>0. && damping>0. &&
               average_ticks>=1. && average_ticks<=240. && int(average_ticks)==average_ticks && fraction<1.;
    }
};
enum class Mode { Air, Land, Lift, Center, Reload, Seek, Verify, Hold, End, Unstick };
struct Search {
    const Settings cfg;
    Monitor obs;
    Center center;
    Rim contact_balance;
    NoiseFloor noise;
    MouthSearch mouth;
    bool checking_yield=false;
    double hold_begin=0.,hold_at=0.,compliant_zero=0.,evidence_time=0.;
    double low_duration=0.,trial_motion=0.,on_rim=0.;
    double release_time=0.,excluded_angle=0.,excluded_dir=0.;
    int negative_tests=0;
    double rejected_path=-1e5,partial_start=-1.,partial_roll=0.,partial_z=0.,partial_drag=0.;
    double near_contact=0.;
    int guided_steps=0;
    double guided_zero=0.,guided_twist=0.,guided_free=0.;
    bool side_relief=false;
    bool navigating=false;
    int flank_leg=0;double flank_zero=0.,flank_time=0.;
    double quiet_axial()const{
        // Empirical variation over one 0.10 s block. The 0.05 N digitizer
        // width is a floor on the low reaction scale, not a success switch.
        return std::max({Monitor::bin,3.*obs.noise_z,3.*noise.sd(2)});
    }
    double trial_load()const{
        // Keep the same guide reference on either side of the shoulder. A
        // force greater than the *lower bound* is a control request, not a test.
        return std::max({cfg.try_n,guiding(),std::min(cfg.seek_n,2.*quiet_axial())});
    }
    bool quiet_after_drop()const{
        if(!denominator)return false;
        const double difference=std::max(quiet_axial(),.5*support);
        return release_value<support-difference && obs.mean[2]<support-.5*difference;
    }
    Mode mode = Mode::Air;
    // Supplied by the collision-screened motion plan before seeking.
    // It is independent of where the key will ultimately be found.
    bool screened_axis=false;
    Six cmd{}, q{}, previous{};
    const char *result = "RUN";
    double entered = 0., steady = 0., spin = 0., swept = 0., most = 0., hold = 0., clear = 0.;
    double first = -1., begin = -1., detected = -1., plateau = 0., drop = 0., loaded = 0., brake = 0.;
    bool watching = false;
    long furthest = 0, waited = 0;
    double aimed = 0., translated = 0.;
    int outer_ticks = 0;
    int changes = 0;
    double end_trial=-1.;
    int catching = 0;
    // Track drag over travel, not just over time. Seed from the
    // measured load whenever the search starts, resumes or reverses.
    // Quotient of two angles lets the same observer follow different speeds.
    double arc_load=0.,frontier=0.,last_sign=0.;
    double load_before(double angle,double sign,double drag){
        if(last_sign!=sign){
            arc_load=drag;frontier=angle;last_sign=sign;
        }
        const double before=arc_load;
        const double step=std::max(0.,sign*(angle-frontier));
        if(step>0.){
            const double window=.5*cfg.bypass_deg*deg;
            arc_load+=step/(window+step)*(drag-arc_load);
            frontier=angle;
        }
        return before;
    }
    bool drag_trial=false, shifted=false, reacquired=false;
    double lift_z=0.,lift_start=0.,pass_angle=0.;
    int recoveries=0;
    double tried_angle=0.,tried_direction=0.;
    bool reversed = false, deferred = false, returning = false;
    double reversal = -1., moved = 0.;
    bool witness = false, direct = false;
    explicit Search(Settings c) : cfg(c), obs(c.dt, c.reserve * deg, true) {
        obs.bounds=c;
        if (!c.valid())
            stop("CONFIG");
        if (c.reserve < c.arc + .15)
            stop("NO_ARC");
    }
    bool done() const { return mode == Mode::End; }
    void go(Mode s) {
        mode = s;
        entered = obs.t;
        steady = 0.;
        ++changes;
    }
    void stop(const char *why) {
        if (!done()) {
            result = why;
            go(Mode::End);
        }
    }
    bool stable(bool ok, double t) {
        steady = ok ? steady + cfg.dt : 0.;
        return steady >= t;
    }
    // Follow a command increment only inside the interval reported by the sensor.
    // The raw samples independently feed the protection and final stationary check.
    void update(const Six &measured) {
        for (int i = 0; i < 6; i++) {
            const double h = (i < 3 ? cfg.mm : cfg.angle) * .5;
            q[i] = std::clamp(q[i] + (cmd[i] - previous[i]), measured[i] - h, measured[i] + h);
        }
        previous = cmd;
    }
    double turn(double goal) const {
        const double e = goal - cmd[5];
        return clip(e / cfg.dt, std::min(cfg.speed_deg_s * deg, std::sqrt(2.*cfg.brake_deg * deg * std::abs(e))));
    }
    // A span measured above the guide can be wider than the real bore.
    // Permit one light re-landing at the midpoint. No simulated diameter
    // or position, and no change to the allowed span, is used for the retry.
    bool retried=false, recentering=false;
    // The circular guide can admit the plug without a loaded key shoulder.
    // Test only after probing both sides of both axes. Compare with the
    // measured position at the end of probing, never with an exact mouth pose.
    double guide_z=0.;
    int quiet_run=0;
    Six centre_return{};
    double guiding() const {
        return retried ? std::max(cfg.guide_n,cfg.retry_guide_n) : cfg.guide_n;
    }
    double pressure() const {
        if(mode==Mode::Seek)return cfg.seek_n;
        if(mode==Mode::Verify)return proof ? cfg.insert_n : trial_load();
        return guiding();
    }
    void follow(Six &v, double d) const {
        const auto &f = obs.filtered;
        const auto &m = obs.mean;
        const double approach=cfg.fraction>0. || cfg.adaptive_floor>0. ? std::min(cfg.try_n,pressure()) : cfg.follow_floor;
        v[2]=clip((1.25*(f[2]-pressure())+3.*std::min(0.,f[2]-approach))/cfg.damping,cfg.feed);
        for (int j : {0, 1}) {
            if (f[2] > .04 || norm(f, 0) > .035)
                v[j] = (mode == Mode::Seek ? .75 : 1.5) * f[j];
            if (center.done())
                v[j] += cfg.centering_gain*(mode==Mode::Seek?cfg.seek_center:1.)*(center.middle[j]-cmd[j]);
            if (f[2] > .05)
                v[3+j]=cfg.align*(mode==Mode::Land?.00064:.0004)*m[3+j];
        }
        if (cfg.align>0. && mode == Mode::Land && d < .32 && f[2] > .06 && norm(f, 0) < .07 && norm(m, 3) > 1.) {
            v[0] = .05 * m[4];
            v[1] = -.05 * m[3]; // contact on flat rim
        }
    }
    // Loss of support is a reason to brake, not permission to declare engagement.
    // Trigger inputs are strictly wrist packets and relative arm feedback.
    // Release is persistent loss of a previously established axial reaction.
    int sample_count = 0;
    // Subtract tare as a rational number. Cross-multiplication makes
    // a window exactly on the threshold unambiguously *not below* it.
    std::array<std::int64_t, 240> samples{};
    double support=0.;
    std::int64_t sum_units = 0, net = 0, denominator = 0;
    double release_value = 0.;
    // Experimental live estimate. Never use a simulator force or a target
    // phase to start or confirm a drop.
    double cutoff()const{
        if(cfg.fraction==0.)return cfg.loss_floor;
        const double bearer=cfg.learn>0.?support:cfg.seek_n;
        const double level=cfg.fraction*bearer;
        if(cfg.baseline_factor<=0.)return level;
        return std::min(level,bearer-cfg.baseline_factor*obs.noise_z);
    }
    bool below(double threshold)const{
        // Exact comparisons for the two historic packet thresholds.
        if(threshold==.025)return 2*net<denominator;
        if(threshold==.03)return 5*net<3*denominator;
        return Monitor::bin*net<threshold*denominator;
    }
    bool released()const{return sample_count>=int(cfg.average_ticks) && below(cutoff());}
    // The zero setting requests an empirical unloaded band, in units of
    // the delivered end-face packet. Do not assume independent samples.
    double unloaded() const {
        if(cfg.run_force>0.)return cfg.run_force;
        const double scale=std::max(Monitor::bin,cfg.baseline_factor*obs.noise_z);
        return std::min({scale,cfg.try_n,cfg.verify_n});
    }
    bool light() const { return denominator>0 && below(unloaded()); }
    double fall_at = -1., stroke_at = -1., declared = -1., tare_z = 0.;
    long stroke_bins = 0;
    bool proof = false;
    bool settling = false;
    double stop_at = 0.;
    // The two-bin shift is an upper bound on the new target, not actual travel.
    // Stop requesting further rotation as soon as the low-load interval ends.
    void go_inside(double sign, Six &v) {
        if (!settling)
            return;
        const auto &f = obs.filtered;
        if (!light() || f[2]>cfg.release_n || exceeds(norm(f,0),cfg.rub_threshold) || exceeds(std::abs(f[5]),cfg.roll_guard) ||
            sign * (stop_at - cmd[5]) <= 0. || braking) {
            settling = false;
            v[5] = 0.;
            return;
        }
        v[5] = clip(turn(stop_at), .5 * cfg.speed_deg_s * deg);
    }
    // Keep elapsed time, angle, direction and already spent recovery budget.
    void rebuild_support() {
        drag_trial=false;catching=0;last_sign=0.;
        fall_at=declared=stroke_at=-1.;
        sum_units=0;sample_count=0;samples={};
        stroke_bins=0;resisted=rested=0;
        go(Mode::Reload);
    }
    void release_monitor(const Sample &in) {
        const auto axial = obs.axial_units;
        auto &slot = samples[sample_count % int(cfg.average_ticks)];
        sum_units += axial - slot;
        slot = axial;
        ++sample_count;
        const int n = std::min(sample_count,int(cfg.average_ticks));
        net = sum_units * obs.count - obs.tare_units * n;
        denominator = std::int64_t(n) * obs.count;
        release_value = denominator > 0 ? Monitor::bin * net / denominator : 0.; // plot only
        if(cfg.learn>0. && sample_count>=(cfg.baseline_factor>0.?int(cfg.average_ticks):n) && mode==Mode::Seek){
            // Slow reference of the prior bearing surface. A loss must not lower its own reference.
            if(release_value>support)support+=cfg.dt/(cfg.sense_time+cfg.dt)*(release_value-support);
            support=std::min(support,1.5*cfg.seek_n);
        }
        stroke_bins=std::lround((tare_z-in.position[2])/cfg.mm);
        if (fall_at < 0. && released())
            fall_at = obs.t;
        if (stroke_at < 0. && stroke_bins >= 3)
            stroke_at = obs.t;
    }
    // A soft turning point imposed by sustained measured drag. Neither the cable
    // stiffness, nor the body or socket's azimuth is available on this interface.
    bool braking = false;
    int resisted = 0, rested = 0, soft_edges = 0;
    void bound_turn(double drag, Six &v) {
        if (cfg.feel != Settings::TorqueReturn)
            return;
        resisted = exceeds(drag,cfg.reverse_moment) ? resisted + 1 : 0;
        if (resisted >= 12 && !braking) {
            braking = true;
            ++soft_edges;
        }
        if (braking) {
            v[5] = 0.;
            rested = std::abs(spin) <= .01 * deg ? rested + 1 : 0;
        }
    }
    Six impulse{};
    bool balanced(double d) {
        // On a tilted edge one side stays loaded. On an evenly seated rim
        // opposing moments cancel over time, even if no single frame is quiet.
        // d is wrist travel from a camera estimate. Its absolute value does
        // not identify a rim; lateral support will be tested independently.
        (void)d;
        if (obs.mean[2] < (cfg.baseline_factor>0.?.45*guiding():.065)) {
            steady = 0.;
            impulse = {};
            return false;
        }
        for (int i = 0; i < 6; i++)
            impulse[i] += cfg.dt * obs.filtered[i];
        steady += cfg.dt;
        if(steady<cfg.approach_settle)
            return false;
        bool arrested = impulse[2] > .80 * guiding() * steady && norm(impulse,0)<cfg.support_ratio*steady;
        bool centered=cfg.align==0. || norm(impulse,3)<8.*impulse[2];
        steady = 0.;
        impulse = {};
        return arrested && centered;
    }
    bool progressing(bool active, double original_z) {
        if (!active) {
            watching = false;
            return true;
        }
        const long now = std::lround(-original_z / cfg.mm);
        if (!watching || now > furthest) {
            watching = true;
            furthest = now;
            waited = 0;
            return true;
        }
        return ++waited < std::llround(cfg.progress_s/cfg.dt);
    }
    void step(const Sample &in) {
        if (done())
            return;
        if (const char *e = obs.check(in, cmd))
            return stop(e);
        noise.observe(in,obs);
        update(in.position);
        const auto &f = obs.filtered;
        const auto &m = obs.mean;
        const double t = obs.t, dt = cfg.dt, age = t - entered, d = -3. - q[2], fz = f[2], side = norm(f, 0);
        // A full-period scan has a seam. Include overlap only inside
        // the IK-checked and cable-budgeted reserve. Retain two bins plus
        // the worst commanded braking distance. No change to local scans.
        const double guard=2.*cfg.angle/deg+cfg.speed_deg_s*cfg.speed_deg_s/(2.*cfg.brake_deg);
        const double arc = (2.*cfg.arc>=360.?std::max(cfg.arc,cfg.reserve-guard):cfg.arc)*deg;
        const double initial = cfg.depart ? 0. : -arc;
        const double sign = cfg.depart ? cfg.depart * (reversed ? -1. : 1.) : 1.;
        const double reach = arc + sign*cfg.axis_shift_deg*deg;
        if (++outer_ticks >= std::llround(cfg.seconds / cfg.dt))
            return stop("TIME");
        Six v{};
        // Monitor motion after the guide or on verification, even before witness.
        // A stall is a refusal, not a signal to force, turn or resume.
        const bool advance = (mode == Mode::Verify && !checking_yield && !navigating) || (mode == Mode::Land && !mouth.active() && (watching || d >= 2.4));
        if (!progressing(advance, in.position[2]))
            return stop("NO_PROGRESS");
        switch (mode) {
        case Mode::Air:
            if (-cmd[2] < 1.6)
                v[2] = -cfg.approach;
            if (obs.ready) {
                if (exceeds(obs.axial(),obs.tolerance(cfg.air_z)) || exceeds(side,cfg.air_xy) || d > -.95)
                    return stop("NO_CLEARANCE");
                // A static packet was exposed at the checkpoint. Give it the full
                // tare window to arrive. No optical feedback enters after Air.
                v[5] = turn(initial);
                const bool agree = std::abs(in.position[5] - initial) < .12 * deg + cfg.angle * .5;
                const bool pointing =
                    agree && std::abs(cmd[5] - initial) < .01 * deg && std::abs(spin) < .04 * deg;
                if (std::hypot(cfg.image_x, cfg.image_y) == 0.) {
                    if (stable(pointing, .16))
                        go(Mode::Land);
                    else if (t > 5. + cfg.arc / cfg.speed_deg_s)
                        return stop("PRETURN");
                } else {
                    // No additional angular grace period. Both guards remain live.
                    aimed = pointing ? aimed + dt : 0.;
                    if (t > 5. + cfg.arc / cfg.speed_deg_s && aimed < .16)
                        return stop("PRETURN");
                    // The lateral move must have settled within its original 25 s.
                    // A wide turn may need longer. It keeps its separate deadline.
                    if (t > 25. && (translated < .16 || t > 5. + cfg.arc / cfg.speed_deg_s))
                        return stop("OPTICAL_TIME");
                    const double dx = cfg.image_x - cmd[0], dy = cfg.image_y - cmd[1];
                    const double cap = .09 * std::clamp((t - 3.4) / .3, 0., 1.);
                    v[0] = 6. * dx;
                    v[1] = 6. * dy;
                    limit(v, 0, cap);
                    const double error =
                        std::hypot(cfg.image_x - in.position[0], cfg.image_y - in.position[1]);
                    const bool aligned = std::hypot(dx, dy) < .003 && error < .15;
                    if (t > 25. && !aligned)
                        return stop("OPTICAL_TIME");
                    translated = aligned ? translated + dt : 0.;
                    if (stable(pointing && aligned, .16))
                        go(Mode::Land);
                }
            }
            break;
        case Mode::Land:
            if(recentering){
                const double dx=centre_return[0]-cmd[0],dy=centre_return[1]-cmd[1];
                if(cmd[2]<centre_return[2]-.002)v[2]=cfg.retreat;
                else if(std::hypot(dx,dy)>cfg.probe_rate*dt){
                    v[0]=dx/dt;v[1]=dy/dt;limit(v,0,cfg.probe_rate);
                }else{center=Center{};recentering=false;}
                break;
            }
            follow(v, d);
            if (d < -.90 && fz < .04)
                v[2] = -cfg.approach;
            if (obs.axial() > obs.tolerance(cfg.sense_n) && first < 0.)
                first = t;
            if(mouth.active()){
                if(const char* why=mouth.move(obs,cmd,q,in.position,guiding(),quiet_axial()/3.,v))
                    return stop(why);
                if(!mouth.active()){
                    impulse={};steady=0.;first=t;
                }
                break;
            }
            // A perfectly aligned plug may enter without a blocked key.
            // Test lateral support and report it as a distinct, unverified depth only.
            if (d >= cfg.goal) {
                direct = true;
                v = {};
                center.begin(cmd, d);
                go(Mode::Center);
                break;
            }
            if (d < 2.4 && first > 0. && t - first > (retried?33.:21.))
                return stop("GUIDE_TIMEOUT");
            if (d < 2.4 && balanced(d)) {
                on_rim=in.position[2];
                clear = cmd[2] + .11;
                go(Mode::Lift);
            }
            break;
        case Mode::Lift:
            v[2] = clip((clear-cmd[2])/dt,cfg.retreat);
            // Release a radial preload *before* identifying the wall pair.
            // A loaded wall must not be turned into a sensor bias.
            if(side>std::max(4.*std::hypot(noise.sd(0),noise.sd(1)),.5*cfg.probe_n)){
                v[0]=f[0];v[1]=f[1];
            }
            if (age > 3.)
                return stop("STILL_LOADED");
            if (stable(side<cfg.probe_n && std::abs(clear-cmd[2])<=cfg.retreat*dt && !exceeds(std::abs(obs.axial()),obs.tolerance(cfg.lift_z)), .16)) {
                center.begin(cmd, d);
                go(Mode::Center);
            }
            break;
        case Mode::Center: {
            // Axial probing is distinct from the spiral on a flat rim.
            // Resume at an unvisited point rather than retrying the same
            // side indefinitely. Keep the original scene time budget.
            const char* reason=age>4.*(2.*(Center::b+Center::c)/cfg.probe_rate+3.)?
                    "PROFILE_TIME":center.advance(obs,noise,in.position,cmd,d,v);
            if(reason){
                if(direct)return stop(reason);
                const bool supported=center.axis>0 || center.model[0].levels>0;
                if(!retried && supported && center.model[0].levels){
                    centre_return=center.middle;
                    if(center.axis<2 && center.model[center.axis].levels)
                        centre_return[center.axis]=center.target[center.axis];
                    retried=true;recentering=true;
                    impulse={};first=-1.;v={};go(Mode::Land);
                    break;
                }
                mouth.start(center.start,t);
                if(mouth.attempts>1)
                    mouth.theta+=Center::c/std::hypot(MouthSearch::b,MouthSearch::b*mouth.theta);
                center=Center{};impulse={};first=-1.;v={};go(Mode::Land);
                break;
            }
            if (center.done()) {
                if (direct) {
                    // A long uninterrupted measured stroke and two complete,
                    // opposed contact chords also establish guidance at depth.
                    // No invented force drop or estimated key orientation.
                    if(-in.position[2]-3.<cfg.goal-cfg.mm || !center.done())return stop("UNCONFIRMED");
                    witness=proof=true;declared=detected=t;
                    hold = in.position[2];
                    go(Mode::Hold);
                } else {
                    contact_balance.rest(obs);
                    guide_z=in.position[2];quiet_run=0;
                    go(Mode::Reload);
                }
            }
            break;
        }
        case Mode::Reload: {
            follow(v, d);
            // A previously supported, centred guide is now free to move.
            // Reuse the same one-way verification; there was no force drop
            // or azimuth estimate. No lateral crossing past a suspected catch.
            const bool fresh=begin<0. && !reacquired && !recoveries && center.done();
            const double retreat=.11; // original height change for the width test
            const double measured=guide_z-in.position[2]-retreat;
            const bool below_shoulder=measured>=.85 && d-(center.depth+retreat)>=.85;
            const double band=quiet_axial();
            const bool free=obs.axial()<=band && norm(m,0)<.105;
            quiet_run=(fresh && below_shoulder && free) ? quiet_run+1 : 0;
            if(quiet_run>=int(cfg.average_ticks)){
                tare_z=guide_z-retreat;
                plateau=center.depth+retreat;
                proof=true;declared=t;support=guiding();
                v={};go(Mode::Verify);break;
            }
            if (d > 1.45 && !fresh) {
                go(Mode::Land);
                break;
            }
            // Give the nominal feed enough time to cover the measured interval.
            if (age > (fresh ? std::max(4.,(.85+retreat+2.*cfg.mm)/cfg.feed+cfg.sense_time) : 4.))
                return stop("NO_RELOAD");
            const bool supported=m[2]>guiding()*(9./14.) && m[2]<guiding()*1.5;
            // After passing a lip the alignment of the compliant grip may change.
            // If the old XY spring fights a sustained side reaction, slowly
            // unload that spring while preserving the normal re-entry checks.
            if (recoveries>0 && supported && norm(m,0)>=.105 && age>=cfg.sense_time)
                for (int j=0;j<2;j++)
                    center.middle[j]+=dt/(cfg.sense_time+dt)*(cmd[j]-center.middle[j]);
            if(stable(supported && norm(m,0)<.105,.16)) {
                begin = t;
                tare_z = in.position[2];
                support=std::min(cfg.seek_n,std::max(0.,m[2]));
                release_time=0.;
                plateau=d;
                moved = swept;
                go(Mode::Seek);
            }
            break;
        }
        case Mode::Seek: {
            follow(v, d);
            contact_balance.balance(obs,noise,cmd,spin,age,v,center.middle);
            const double drag = -sign * f[5];
            if(exceeds(side,cfg.jam_side)||exceeds(drag,cfg.jam_twist)||
                stable((exceeds(side,cfg.rub_threshold)||exceeds(drag,cfg.rub_moment)) && d-plateau<.16,.05))
                return stop("JAM");
            v[5] =
                turn(sign*reach)*std::clamp(1.-std::max(cfg.ramp_side>0.?(side-cfg.ramp_side)/cfg.ramp_side:0.,
                                  cfg.ramp_moment>0.?(drag-cfg.ramp_moment)/cfg.ramp_moment:0.),.12,1.);
            // Keep all protection, force feedback and verification logic.
            if (cfg.feel == Settings::Wait) {
                v[5] = 0.;
                if (age >= 68.25)
                    return stop("WAIT_END");
            }
            // Height hold in place of axial pressure only while scanning.
            if (cfg.feel == Settings::FixedHeight)
                v[2] = 0.;
            bound_turn(drag, v);
            if (fz > .04 && side < .12)
                loaded += dt;
            // Slow movement of the support plane under a rolling
            // correction must not accumulate as a later free stroke.
            if(m[2]>.8*cfg.seek_n && !released() && !catching && release_time==0.){
                plateau=d;tare_z=in.position[2];stroke_at=-1.;
                fall_at=-1.;
            }
            release_monitor(in);
            // A short loss can also occur when a single key crosses a different slot.
            // Keep following at reduced speed, and recover normal speed on reloading.
            if(cfg.latch_bins>0. && released())v[5]*=cfg.slow_ratio;
            // A key can begin to slide while the gripper has barely moved.
            // A sudden opposing moment may then be a sidewall. End the turn
            // and request a short, low-load trial. This is not entry proof.
            const double threshold=4.*obs.noise_delta+20.*std::max(cfg.guide_n,cfg.seek_n);
            const bool side_watch=cfg.bypass_deg>0. && cfg.feel==Settings::TorqueReturn;
            const double earlier=side_watch?load_before(in.position[5],sign,drag):drag;
            const bool growing=side_watch && drag-std::max(0.,earlier)>threshold;
            const bool corner=cfg.feel!=Settings::Wait && age>.12 && !braking && (stroke_bins>0 || (cfg.bypass_deg>0. && cfg.feel==Settings::TorqueReturn)) &&
                       (drag-std::max(0.,-sign*m[5])>threshold || growing);
            catching=corner?catching+1:0;
            const bool stop_for_drag=catching>=3;
            // After a drop, a lower trial force cannot drive the peg
            // forward if the remaining reaction is higher. Stay slow.
            // A quiet opening and one encoder bin permit braking early;
            // the travel evidence for actual insertion is unchanged.
            // Rotation slows on unloading. Stop on stroke corroborated by
            // persistent loss, or a sustained lateral resistance under roll.
            release_time=quiet_after_drop()?release_time+dt:0.;
            const bool fresh_angle=excluded_dir!=sign || swept-rejected_path>2.*cfg.angle/deg ||
                        std::abs(in.position[5]-excluded_angle)>=cfg.angle-1.e-10;
            // One shifted encoder bin is ambiguous. Demand continuous
            // unloading, or the second increment after the yaw brake.
            const bool forward=(stroke_bins>=cfg.latch_bins && released()) ||
                              (fresh_angle && stroke_bins>=1 && release_time>=.070);
            if (stop_for_drag || (fall_at>=0. && (cfg.latch_bins==0. || (released() && forward)))) {
                end_trial=-1.;
                drag_trial=stop_for_drag && cfg.bypass_deg>0. && cfg.feel==Settings::TorqueReturn && stroke_bins<2;
                declared = t;
                drop = fz;
                brake = cmd[5];
                v[5] = 0.;
                settling = !stop_for_drag && cfg.feel == Settings::Inset && sign * spin > .01 * deg && !braking;
                stop_at = sign * std::min(reach, sign*brake+cfg.coast_bins*cfg.angle);
                go_inside(sign, v);
                low_duration=0.;trial_motion=0.;checking_yield=false;
                partial_start=-1.;navigating=false;near_contact=0.;
                go(Mode::Verify);
            } else if ((braking && rested >= 36) || (!braking && std::abs(cmd[5] - sign * reach) < .005 * deg &&
                                                     std::abs(spin) < .03 * deg && age > .5)) {
                // When resistance falls as the drive reaches a planned limit,
                // the axial sensor may not have resolved the yield yet. Hold
                // this angle during one normal trial window. Do not bypass a
                // torque stop, change the angular budget or skip verification.
                if(!braking && cfg.feel==Settings::TorqueReturn && cfg.latch_bins>0.) {
                    if(end_trial<0. && released())end_trial=t;
                    if(end_trial>=0. && t-end_trial<cfg.progress_s) {
                        v[5]=0.;
                        break;
                    }
                }
                end_trial=-1.;
                // At the end of the opposite arc, allow only a single
                // return to the deferred side. Never extend time or travel.
                if(!cfg.depart || returning || (reversed && !deferred))
                    return stop(braking ? "TORQUE_EDGE" : "ARC_END");
                if(deferred){
                    deferred=false;returning=true;reversed=false;
                }else{
                    reversed=true;reversal=t;
                }
                braking = false;
                rested = resisted = 0;
                v[5] = 0.;
            }
            break;
        }
        case Mode::Verify: {
            release_monitor(in);
            if(exceeds(side,cfg.jam_side)||exceeds(std::abs(f[5]),cfg.jam_twist))
                return stop("JAM");
            // Trigger once, brake using the existing acceleration bound and test
            // permission to advance under the same small load. No torque reversal.
            if(!proof) {
                // A motion command alone cannot prove engagement. Require a
                // measured low-resistance stroke over successive input blocks.
                trial_motion=std::max(trial_motion,tare_z-in.position[2]);
                low_duration=quiet_after_drop()?low_duration+dt:std::max(0.,low_duration-dt);
                go_inside(sign, v);
                if (drag_trial && age>=.9 && stroke_bins<=1 && !light() && !settling &&
                    obs.axial()>=cfg.verify_n && std::abs(spin)<.01*deg) {
                    // Side drag and a stalled trial at the shoulder. Lift only
                    // when the attempted insertion did not make axial progress.
                    // Several separate obstructing lips are possible on a long arc.
                    // Stop if another release on the same leg has not even
                    // produced half the requested motion at the hand encoder.
                    if(recoveries && tried_direction==sign &&
                       sign*(in.position[5]-tried_angle)<.5*cfg.bypass_deg*deg)
                        return stop("REPEATED_CATCH");
                    tried_direction=sign;
                    tried_angle=in.position[5];
                    ++recoveries;shifted=false;
                    lift_start=in.position[2];lift_z=cmd[2]+3.*cfg.mm;
                    if(cfg.defer_first && cfg.depart && !reversed && !returning && !deferred && sign*cmd[5]+cfg.bypass_deg*deg>=reach){
                        // Unload and revisit the known side of this obstruction.
                        // Resistance does not tell us which direction is correct.
                        deferred=true;reversed=true;reversal=t;
                        pass_angle=sign*std::max(-arc+sign*cfg.axis_shift_deg*deg,sign*cmd[5]-cfg.bypass_deg*deg);
                    }else{
                        pass_angle=sign*std::min(reach,sign*cmd[5]+cfg.bypass_deg*deg);
                    }
                    v={};
                    go(Mode::Unstick);
                    break;
                }
                if (!settling && stroke_bins >= 3 && std::abs(spin)<.01*deg &&
                    (low_duration>=.10 || (stroke_bins>=5 && obs.mean[2]<trial_load())))
                    proof = true;
                else if (age >= 4. && !navigating && partial_start<0.)
                    return stop("NO_YIELD");
            }
        }
            follow(v, d);
            // With yaw stopped, guard against compliance masquerading as
            // genuine advance. Pause at constant target and check that two
            // encoder readings separated by the settling time agree.
            // The first key can sit on the shoulder at a tilt. A local
            // drop alone then overstates insertion. Require the delivered
            // axial position also to cover the nominal shoulder, one
            // chamfer of pose uncertainty and the free-stroke test.
            if(!witness && proof && !navigating && !checking_yield && stroke_bins>=10 && d-plateau>=.85 &&
               d>=.762+Center::b+.85 && obs.axial()<=std::max(quiet_axial(),.5*guiding())){
                checking_yield=true;hold_begin=t;hold_at=in.position[2];compliant_zero=0.;evidence_time=0.;
            }
            if(checking_yield){
                v={};
                if(t-hold_begin>=.14){compliant_zero+=dt*obs.axial();evidence_time+=dt;}
                if(t-hold_begin>=.38){
                    const bool held=hold_at-in.position[2]>=-cfg.mm-1.e-8 && stroke_bins>=9;
                    const bool released_axial=compliant_zero/evidence_time<=std::max(quiet_axial(),.5*guiding());
                    if(!held||!released_axial)return stop("REBOUND");
                    witness=true;detected=t;checking_yield=false;
                    guided_zero=cmd[5];guided_twist=m[5];guided_free=m[5];
                }
                break;
            }
            // Once the shoulder is clear, a guide-side jam changes the
            // reaction while forward stroke stops. Compare torsion with its
            // *local* sliding value so cable torque is not taken as a key load.
            if(witness){
                if(waited*dt<cfg.mm/cfg.feed && !side_relief){
                    guided_free+=dt/(.45+dt)*(m[5]-guided_free);
                }else if(waited*dt>=cfg.mm/cfg.feed+2.*cfg.sense_time &&
                         obs.axial()>quiet_axial() && !side_relief){
                    side_relief=true;guided_twist=guided_free;
                }
                if(side_relief){
                    // Release the old lateral spring equilibrium under load.
                    // A bounded rotation is permitted only while stalled,
                    // and only with a resolved reaction change.
                    for(int j=0;j<2;j++)center.middle[j]+=dt/(4.*cfg.sense_time+dt)*(cmd[j]-center.middle[j]);
                    const double dx=m[5]-guided_twist;
                    if(waited*dt>=cfg.mm/cfg.feed && std::abs(dx)>4.*obs.noise_delta){
                        const double step=std::copysign(.25*cfg.speed_deg_s*deg,dx);
                        const double budget=std::min(.5*cfg.bypass_deg*deg,5.*cfg.angle);
                        const double aim=std::clamp(guided_zero+std::copysign(budget,dx),
                            -arc+cfg.axis_shift_deg*deg,arc+cfg.axis_shift_deg*deg);
                        v[5]=clip((aim-cmd[5])/dt,std::abs(step));
                    }
                }
            }
            // A partially entered key can stop on the flank after the
            // shoulder has yielded. Keep a compliant low axial demand while
            // finishing a fraction of the search arc. Stop on renewed
            // axial advance or opposed torque. Never use the true slot angle.
            if(navigating){
                // At a partial stroke a flank can arrest one key. With
                // lateral compliance, measure both sides of the bracket
                // around the observed yield. End at renewed free stroke,
                // opposing torque, the original arc or the time bound.
                if(cfg.contact_recovery){
                    const double dir=flank_leg==0?-sign:sign;
                    const double limit=std::clamp(partial_roll+dir*cfg.bypass_deg*deg,
                        -arc+cfg.axis_shift_deg*deg,arc+cfg.axis_shift_deg*deg);
                    const bool went=partial_z-in.position[2]>=1.99*cfg.mm && quiet_after_drop();
                    const bool bound=dir*(limit-cmd[5])<=.5*cfg.angle;
                    const double threshold=std::max(4.*obs.noise_delta,20.*guiding());
                    const bool opposed=-dir*(m[5]-flank_zero)>threshold &&
                        t-flank_time>2.*cfg.sense_time;
                    const double slow=std::min(.25*cfg.speed_deg_s*deg,cfg.angle/(2.*cfg.sense_time));
                    const double budget=2.*cfg.bypass_deg*deg/slow+cfg.sense_time;
                    for(int j=0;j<2;++j)center.middle[j]+=dt/(4.*cfg.sense_time+dt)*(cmd[j]-center.middle[j]);
                    if(went||t-flank_time>=budget){
                        // Another staggered key can touch after real
                        // advance. Only a new stroke can re-arm the probe.
                        if(went)partial_start=-1.;
                        navigating=false;steady=0.;v[5]=0.;
                    }else if(bound || opposed){
                        v[5]=0.;
                        if(flank_leg==0){flank_leg=1;flank_time=t;}
                        else {navigating=false;steady=0.;}
                    }else v[5]=dir*slow;
                    break;
                }
                const double travel=sign*(cmd[5]-partial_roll);
                const bool went=partial_z-in.position[2]>=1.99*cfg.mm && quiet_after_drop();
                const double oppose=-sign*m[5]-partial_drag;
                const bool bound=travel>=cfg.bypass_deg*deg || sign*cmd[5]>=reach-.5*cfg.angle;
                const bool block=oppose>std::max(4.*obs.noise_delta,20.*guiding());
                if(went||bound||block||t-partial_start>=4.){
                    navigating=false;steady=0.;v[5]=0.;
                }else{
                    v[5]=sign*std::min(.25*cfg.speed_deg_s*deg,cfg.angle/(2.*cfg.sense_time));
                }
                break;
            }
            // Until verified, any arrested, resolvable yielding stroke can
            // still be a single key touching the far edge. Do not split
            // the contact hypothesis at an arbitrary bin below witness.
            if (!witness && stable(obs.axial()>std::max(cfg.verify_n,quiet_axial()), 1.)) {
                if(!witness && partial_start<0. && stroke_bins>=2 &&
                   d-plateau>cfg.mm && cfg.bypass_deg>0. && std::abs(spin)<.01*deg){
                    navigating=true;partial_start=t;partial_roll=cmd[5];partial_z=in.position[2];
                    flank_leg=0;flank_zero=m[5];flank_time=t;
                    partial_drag=-sign*m[5];++guided_steps;steady=0.;
                    break;
                }
                // A preliminary unloading cue was followed by only one or two
                // encoder bins, and the movement then returned to the shelf.
                // Never continue across a verified obstruction or a suspected
                // side catch. Rebuild the support at the SAME commanded angle.
                if(!proof && !witness && !drag_trial && !settling &&
                   stroke_at<0. && std::abs(stroke_bins)<=2 && std::abs(spin)<.01*deg &&
                   std::abs(d-plateau)<=2.*cfg.mm){
                    // A false unloading is evidence of a supporting face
                    // at this azimuth. Restore support and keep angular
                    // coverage. Never repeatedly test a static packet.
                    if(excluded_dir==sign && swept-rejected_path<=2.*cfg.angle/deg &&
                       std::abs(in.position[5]-excluded_angle)<.5*cfg.angle)
                        return stop("NO_ANGULAR_PROGRESS");
                    excluded_angle=in.position[5];excluded_dir=sign;rejected_path=swept;
                    ++negative_tests;reacquired=true;
                    v={};
                    rebuild_support();
                    break;
                }
                return stop("BLOCKED");
            }
            // The 6 mm seam changes only the integrator. Once a sustained
            // bearing returns within the measured checkpoint interval, enable
            // the fine contact solver instead of demanding extra displacement.
            {
            const double from_shoulder=cfg.goal-.762;
            const bool near=witness && stroke_bins*cfg.mm>=from_shoulder+cfg.mm &&
                            d-plateau>=from_shoulder && obs.axial()>quiet_axial();
            near_contact=near?near_contact+dt:0.;
            if (d-plateau>=cfg.goal+cfg.extra_mm-.76 || near_contact>=.5) {
                if (!witness)
                    return stop("UNCONFIRMED");
                hold = in.position[2];
                v = {};
                go(Mode::Hold);
            }
            }
            break;
        case Mode::Unstick: {
            if(age>7.0)return stop("CATCH_TIMEOUT");
            const bool free=std::abs(obs.axial())<=obs.tolerance(cfg.lift_z);
            // The pilot remains inside its chamfer during relief. Permit
            // compliant transverse motion if the side wall comes back.
            const double band=std::max(3.*std::hypot(noise.sd(0),noise.sd(1)),cfg.probe_n);
            if(side>band){
                for(int j=0;j<2;j++){
                    v[j]=f[j]*(1.-band/side);
                    center.middle[j]+=dt/(cfg.sense_time+dt)*(cmd[j]-center.middle[j]);
                }
            }
            if(!shifted) {
                v[2]=clip((lift_z-cmd[2])/dt,cfg.retreat);
                if(stable(std::abs(lift_z-cmd[2])<=cfg.retreat*dt &&
                    in.position[2]-lift_start>=1.99*cfg.mm && free,.16)){
                    shifted=true;steady=0.;
                }
            } else {
                // Cross the obstructing lip with pressure removed, then
                // establish a fresh reference. The original travel and
                // time budgets still apply. No phase signal is consulted.
                if(!free && stable(true,.16)){
                    // Return to support at the current azimuth. A partial
                    // bypass may be the actual opening, so never force the
                    // remaining angle against a new contact.
                    v={};rebuild_support();break;
                }
                if(free)steady=0.;
                v[5]=free ? turn(pass_angle) : 0.;
                if(free && std::abs(pass_angle-cmd[5])<.005*deg && std::abs(spin)<.01*deg){
                    contact_balance.rest(obs);
                    rebuild_support();
                }
            }
            break;
        }
        case Mode::Hold:
            if (std::abs(in.position[2] - hold) > .15)
                return stop("REBOUND");
            if (age >= cfg.cycle_s)
                return stop(witness && proof ? "DEPTH" : "UNCONFIRMED");
            return;
        case Mode::End:
            return;
        }
        limit(v,0,cfg.xy_rate);
        // A tilt of the estimated face moves the bulky wrist at
        // the other end of a 0.45 m tool. Keep tangential and axial
        // compliance. When the wrist turns into the opposite half-plane
        // return the tilt to the axis for which the arm was screened.
        const double opposing=std::max(0.,-std::cos(cmd[5]));
        if(screened_axis && opposing>0.){
            for(int i=3;i<5;i++)
                v[i]=(1.-opposing)*v[i]-opposing*cmd[i]/cfg.cycle_s;
        }
        limit(v,3,cfg.tilt_rate);
        spin+=clip(v[5]-spin,cfg.brake_deg*deg*dt);
        v[5] = spin;
        for (int j = 0; j < 6; j++)
            cmd[j] += v[j] * dt;
        swept += dt * std::abs(spin) / deg;
        most = std::max(most, std::abs(cmd[5]) / deg);
        if (obs.outside(cmd))
            stop("TRAVEL");
    }
};
} // namespace connector
