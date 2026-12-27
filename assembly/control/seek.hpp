// Simulation only. No plant state, contact tags, image, CAD or cable model.
// Relative target in mm and rad. +Z points out. Forces in N, moments in N mm.
#pragma once
#include "center.hpp"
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
    Mode mode = Mode::Air;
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
    double midway=0.;
    double guiding() const {
        return retried ? std::max(cfg.guide_n,cfg.retry_guide_n) : cfg.guide_n;
    }
    double pressure() const {
        if(mode==Mode::Seek)return cfg.seek_n;
        if(mode==Mode::Verify)return proof ? cfg.insert_n : cfg.try_n;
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
        if (d < .12 || obs.mean[2] < (cfg.baseline_factor>0.?.45*guiding():.065)) {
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
        update(in.position);
        const auto &f = obs.filtered;
        const auto &m = obs.mean;
        const double t = obs.t, dt = cfg.dt, age = t - entered, d = -3. - q[2], fz = f[2], side = norm(f, 0);
        const double arc = cfg.arc * deg;
        const double initial = cfg.depart ? 0. : -arc;
        const double sign = cfg.depart ? cfg.depart * (reversed ? -1. : 1.) : 1.;
        const double reach = arc + sign*cfg.axis_shift_deg*deg;
        if (++outer_ticks >= std::llround(cfg.seconds / cfg.dt))
            return stop("TIME");
        Six v{};
        // Monitor motion after the guide or on verification, even before witness.
        // A stall is a refusal, not a signal to force, turn or resume.
        const bool advance = (mode == Mode::Verify) || (mode == Mode::Land && (watching || d >= 1.45));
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
            follow(v, d);
            if (d < -.90 && fz < .04)
                v[2] = -cfg.approach;
            if (obs.axial() > obs.tolerance(cfg.sense_n) && first < 0.)
                first = t;
            // A perfectly aligned plug may enter without a blocked key.
            // Test lateral support and report it as a distinct, unverified depth only.
            if (d >= cfg.goal) {
                direct = true;
                v = {};
                center.begin(cmd, d);
                go(Mode::Center);
                break;
            }
            if (d < 1.45 && first > 0. && t - first > (retried?33.:21.))
                return stop("GUIDE_TIMEOUT");
            if (d < 1.45 && balanced(d)) {
                clear = cmd[2] + .11;
                go(Mode::Lift);
            }
            break;
        case Mode::Lift:
            v[2] = clip((clear-cmd[2])/dt,cfg.retreat);
            if (age > 2.)
                return stop("STILL_LOADED");
            if (stable(std::abs(clear-cmd[2])<=cfg.retreat*dt && !exceeds(std::abs(obs.axial()),obs.tolerance(cfg.lift_z)), .16)) {
                center.begin(cmd, d);
                go(Mode::Center);
            }
            break;
        case Mode::Center:
            if (age>17.)return stop("CENTER_TIMEOUT");
            if(recentering){
                const int j=center.axis;
                const double delta=midway-cmd[j];
                v[j]=clip(delta/dt,cfg.probe_rate);
                if(std::abs(delta)<cfg.probe_rate*dt){
                    center=Center{};
                    recentering=false;
                    impulse={};
                    go(Mode::Land);
                }
                break;
            }
            if (const char *e = center.advance(obs, q, cmd, d, v)){
                if(cfg.retry_guide_n>0. && !retried && !direct && std::string_view(e)=="WIDTH"){
                    midway=.5*(center.plus+cmd[center.axis]);
                    retried=recentering=true;
                    v={};
                    break;
                }
                return stop(e);
            }
            if (center.done()) {
                if (direct) {
                    hold = in.position[2];
                    go(Mode::Hold);
                } else {
                    guide_z=in.position[2];quiet_run=0;
                    go(Mode::Reload);
                }
            }
            break;
        case Mode::Reload: {
            follow(v, d);
            // A previously supported, centred guide is now free to move.
            // Reuse the same one-way verification; there was no force drop
            // or azimuth estimate. No lateral crossing past a suspected catch.
            const bool fresh=begin<0. && !reacquired && !recoveries && center.done();
            const double retreat=.11; // original height change for the width test
            const double measured=guide_z-in.position[2]-retreat;
            const bool below_shoulder=measured>=.85 && d-(center.depth+retreat)>=.85;
            const double band=cfg.run_force>0.?obs.tolerance(cfg.run_force):unloaded();
            const bool free=obs.axial()<=band && norm(m,0)<.105;
            quiet_run=(fresh && below_shoulder && free) ? quiet_run+1 : 0;
            if(quiet_run>=int(cfg.average_ticks)){
                tare_z=guide_z-retreat;
                plateau=center.depth+retreat;
                proof=true;declared=t;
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
                plateau=d;
                moved = swept;
                go(Mode::Seek);
            }
            break;
        }
        case Mode::Seek: {
            follow(v, d);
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
            const bool forward=(stroke_bins>=cfg.latch_bins && below(cfg.try_n))
                              || (stroke_bins>=1 && light());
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
            if (!proof) {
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
                    if(cfg.defer_first && cfg.depart && !reversed && !returning && !deferred){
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
                if (!settling && stroke_bins >= 3 && light() && std::abs(spin) < .01 * deg)
                    proof = true;
                else if (age >= 4.)
                    return stop("NO_YIELD");
            }
        }
            follow(v, d);
            if (stable(obs.axial()>cfg.verify_n && d - plateau < .85, 1.)) {
                // A preliminary unloading cue was followed by only one or two
                // encoder bins, and the movement then returned to the shelf.
                // Never continue across a verified obstruction or a suspected
                // side catch. Rebuild the support at the SAME commanded angle.
                if(!proof && !witness && !drag_trial && !settling && !reacquired &&
                   stroke_at<0. && std::abs(stroke_bins)<=1 && std::abs(spin)<.01*deg &&
                   std::abs(d-plateau)<=2.*cfg.mm){
                    reacquired=true;
                    v={};
                    rebuild_support();
                    break;
                }
                return stop("BLOCKED");
            }
            if (!witness && d - plateau >= .85 && obs.axial()<cfg.verify_n+.01) {
                if (!proof)
                    return stop("UNCONFIRMED");
                witness = true;
                detected = t;
            }
            if (d-plateau>=cfg.goal+cfg.extra_mm-.76) {
                if (!witness)
                    return stop("UNCONFIRMED");
                hold = in.position[2];
                v = {};
                go(Mode::Hold);
            }
            break;
        case Mode::Unstick: {
            if(age>7.0)return stop("CATCH_TIMEOUT");
            const bool free=std::abs(obs.axial())<=obs.tolerance(cfg.lift_z);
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
                if(!free && stable(true,.16))return stop("CATCH_RELOAD");
                if(free)steady=0.;
                v[5]=free ? turn(pass_angle) : 0.;
                if(free && std::abs(pass_angle-cmd[5])<.005*deg && std::abs(spin)<.01*deg){
                    rebuild_support();
                }
            }
            break;
        }
        case Mode::Hold:
            if (std::abs(in.position[2] - hold) > .15)
                return stop("REBOUND");
            if (age >= cfg.cycle_s)
                return stop(direct ? "UNKEYED" : "DEPTH");
            return;
        case Mode::End:
            return;
        }
        limit(v,0,cfg.xy_rate);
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
