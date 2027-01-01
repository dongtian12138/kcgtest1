#include "digit_meter.hpp"
// Continuous dynamics from a carried, free six-DOF plug to the keyed entrance.
// Wrist packets drive the search. All true-state observations stay in the audit layer.
// Separately evaluate the contacts on socket walls and the three fingers.
#include "observe.hpp"
#include "axis_filter.hpp"
#include "tap.hpp"
#include "coverage.hpp"
#include "bars.hpp"
#include "wrist.hpp"
#include <chrono>
#include <sstream>
#include <fstream>
namespace held {
using Clock = std::chrono::steady_clock;
std::string attempt(mjModel *m, mjData *d, mjModel *mk, mjData *k, double *wire, const double *est,
                    const Trial &a, const std::vector<float> &noise, double *score, const char *logname,
                    double *positions, int capacity, const double *elbow) {
    Topology bodies(m);
    const double dt = bodies.dt;
    double start = d->time;
    if (mk->nv != 7 || mk->nkey != 1 || bodies.wrist != mj_name2id(mk, mjOBJ_BODY, "frozen_hand"))
        throw std::runtime_error("controller model mismatch");
    Pose guess{};
    for (int j = 0; j < 3; j++) {
        std::copy_n(est + 4 * j, 3, &guess.r[3 * j]);
        guess.p[j] = est[j * 4 + 3];
    }
    auto orth = mm(guess.r, transpose(guess.r));
    for (int i = 0; i < 9; i++)
        if (abs(orth[i] - (i % 4 == 0)) > 1.e-6)
            throw std::runtime_error("bad estimated axes");
    if (mju_dot3(cross(v3(guess.r.data()), v3(guess.r.data() + 3)).data(), guess.r.data() + 6) < .999999)
        throw std::runtime_error("invalid estimate");
    reset(mk, k, guess, d->ctrl);
    mj_kinematics(m, d);
    const Pose origin = Pose::body(d, bodies.tool);
    const Pose socket = Pose::body(d, bodies.shell);
    const Pose initial = Pose::body(d, bodies.wrist).inverse() * origin;
    const auto pose0 = (socket.inverse() * origin).values();
    Servo servo(mk, k, d);
    servo.bounds.xy=a.cart_xy;servo.bounds.axial=a.cart_z;
    servo.bounds.tilt=a.cart_tilt;servo.bounds.yaw=a.cart_yaw;
    servo.motor_rate=a.motor_rate;
    servo.plus_gain=a.redundancy_positive;
    servo.minus_gain=a.redundancy_negative;
    double prior_encoder=0.,prior_diagnostic=0.;
    auto continuous_angle=[](double& previous,Vec& observation){
        const double turn=360.*rad;
        observation[5]+=turn*std::nearbyint((previous-observation[5])/turn);
        previous=observation[5];
    };
    Sensor sensor(a, noise, dt);
    Space space;
    ScanAudit scan;
    Bars bars(m);
    Obstacle block{a.axial_k > 0. ? a.axial_bias : 1.e6, 10.};
    Tap tap(m, logname, a.log);
    Digitizer wrist(a);
    Port port(a);
    Engine ctl(port.trial, dt);
    ctl.instance.screened_axis=elbow[1]<-1.5;
    ctl.fingers.begin(d->ctrl+8);
    ctl.packets.open(logname,ctl.instance.cfg,ctl.fingers.initial);
    KinematicAudit audit(bodies.hz);
    Supervisor review;
    Extra extra;
    Tether cable(wire);
    Scores grasp;
    Vec truth{}, fast{}, lp{};
    double before_edge = 1.e3, edge = 1.e3, at_end = 1.e3, onset = 1.e3;
    double last_min = 1.e3, when = -1.;
    constexpr auto cn = connector::Mode::Center;
    constexpr auto hn = connector::Mode::Hold;
    double fraw[4]{}, ffast[4]{}, fslow[4]{};
    double excess = 0., rapid = 0., coverage = 0., peak_age = 0., time_load = 0.;
    int n = 0, prev = -1, frames = 0;
    double peak_r = 0., peak_z = 0., peak_tilt = 0., peak_yaw = 0., drag = 0., mx = 0., sum = 0.;
    double sigma = 1. / 960.;
    std::ofstream tr;
    if (logname && logname[0]) {
        tr.open(logname);
        if (!tr)
            throw std::runtime_error("cannot write trace");
        tr << std::setprecision(11) << "time,state,x,y,z,tx,ty,yaw";
        for (auto k : {"enc", "cmd", "raw", "filter", "wall", "rel"})
            for (char c : std::string("xyzabc"))
                tr << ',' << k << '_' << c;
        tr << ",f1,f2,f3,overlap,pad_um,spin,torque,c1,c2,c3,c4,c5,c6,c7\n";
    }
    // Output-only bit comparison for a same-build restart, including samples
    // omitted by the decimated traces. Not an authenticity check.
    uint64_t check = 14695981039346656037ULL;
    auto fold = [&check](const double *d, int n) {
        for (int h = 0; h < n; h++) {
            uint64_t x;
            std::memcpy(&x, d + h, sizeof(x));
            check ^= x;
            check *= 1099511628211ULL;
        }
    };
    separating::Cylinder filter;
    separating::Cylinder::Scoped scope(filter,m,d,!std::getenv("KCG_ORIGINAL"));
    auto tick = Clock::now();
    while (!ctl.done()) {
        const double elapsed = (n + 1.) * dt;
        servo.read(d->qpos);
        servo.feedforward(d->qfrc_applied);
        mj_kinematics(m, d);
        const Pose body = Pose::body(d, bodies.tool);
        const Pose hand = Pose::body(d, bodies.wrist);
        auto travel = (origin.inverse() * body).values();
        continuous_angle(prior_diagnostic,travel);
        const auto rel = ((hand * initial).inverse() * body).values();
        if (capacity > 0) {
            if (frames == capacity)
                throw std::runtime_error("trajectory capacity");
            double *frame = positions + 31 * frames++;
            frame[0] = d->time;
            std::copy_n(d->qpos, m->nq, frame + 1);
        }
        space.add(socket.inverse() * body, d->qpos[28], dt);
        cable.apply(m, d, bodies, body);
        if(scope.used)filter.update();
        block.apply(m, d, bodies, socket, body, n * dt);
        coupling::advance(m,d);
        cable.observe(m,d,bodies);
        if (d->time < start + elapsed - .25 * dt)
            throw std::runtime_error("unstable");
        // At the controller port only wrist signals and estimated FK are visible.
        Vec raw = servo.load(d->sensordata, a);
        auto reading=wrist.observe(d->sensordata,servo,n);
        auto encoder=servo.observation();
        continuous_angle(prior_encoder,encoder);
        sensor.measure(n,encoder,reading);
        double age=data_age(n,sensor)+max(0.,(sensor.period-1)*sigma)+wrist.age_steps()*dt;
        auto prior = ctl.instance.mode;
        port.observe(sensor, n);
        // Read only the three finger encoders at the controller boundary.
        ctl.step(sensor.q,sensor.measured,age,
                 {quant(d->qpos[9],kit::tick),quant(d->qpos[13],kit::tick),quant(d->qpos[18],kit::tick)});
        if(ctl.inner%ctl.stride==0){
            d->ctrl[7]=ctl.fingers.palm;
            std::copy_n(ctl.fingers.command.begin(),3,d->ctrl+8);
        }
        // Minimum-norm joint motion near neutral. Gradually recruit the
        // elbow as the seventh joint consumes the reserved roll arc.
        const double phi=.5*(servo.previous_goal+ctl.cmd()[5]);
        auto schedule=[](double u,double delay){
            if(delay < -1.5){
                constexpr double peak=.85;
                u=std::clamp(u,0.,1.);
                const double a=u<=peak?0.:peak,b=u<=peak?peak:1.;
                return u+(u<=peak?-1.:1.)*(-delay)*M_PI/(2.*(b-a))*std::sin(M_PI*(u-a)/(b-a));
            }
            if(delay<0.)return std::min(1.,u);
            const double r=std::clamp((u-delay)*8.+.5,0.,1.);
            return r*r*(3.-2.*r);
        };
        servo.plus_gain=a.redundancy_positive*schedule(std::abs(phi)/((a.span+a.axis_shift_deg)*rad),elbow[1]);
        servo.minus_gain=a.redundancy_negative*schedule(std::abs(phi)/((a.span-a.axis_shift_deg)*rad),elbow[0]);
        if (!ctl.done() && !servo.update(d->ctrl, ctl.cmd()))
            ctl.stop("ARM_LIMIT");
        // Independent grading, no feedback or early success from these values.
        n++;
        Contact c(m, d, bodies);
        j35meter::sample(m,d,bodies.tip.data(),bodies.tool,bodies.ring,bodies.shell,1);
        block.score(c);
        bars.add(m, d, elapsed);
        audit.observe(travel, n - 1, Port::phase(prior), dt, c.normal > .001);
        port.report(travel, prior, c, dt);
        fold(d->qpos, m->nq);
        fold(d->qvel, m->nv);
        fold(d->ctrl, m->nu);
        fold(d->sensordata, 6);
        fold(sensor.q.data(), 6);
        fold(sensor.measured.data(), 6);
        fold(ctl.cmd().data(), 6);
        fold(c.f.data(), 3);
        fold(c.moment.data(), 3);
        fold(c.digits.data(), 3);
        truth = (socket.inverse() * body).values();
        review.observe(truth, raw, ctl, c.distance, c.socket, c.unexpected, elapsed, dt, pose0[5]);
        extra.observe(m, d, ctl, truth, travel, sensor.measured, age, dt, n);
        double level = review.geometry.engaged.slot;
        if (level < last_min) {
            when = elapsed;
            last_min = level;
        }
        if (prior != cn && prior != hn && edge == 1.e3)
            before_edge = level;
        if (prior == cn)
            edge = level;
        if (prior == hn)
            at_end = level;
        if (prior == cn && onset == 1.e3)
            onset = -truth[2];
        auto loads = c.local(socket);
        scan.add(prior, ctl, truth, loads, raw, dt, n);
        tap.add(n, m, d, bodies, raw, sensor, ctl, loads, c, truth, rel, wire, block);
        for (int j = 0; j < 6; j++) {
            fast[j] += dt / (.008 + dt) * (loads[j] - fast[j]);
            lp[j] += dt / (.05 + dt) * (loads[j] - lp[j]);
        }
        Supervisor::update(fraw, loads);
        Supervisor::update(ffast, fast);
        Supervisor::update(fslow, lp);
        if (connector::Monitor::overload(loads))
            excess += dt;
        if (connector::Monitor::overload(fast))
            rapid += dt;
        if (c.normal > .001)
            time_load += dt;
        coverage = max(coverage, c.single);
        peak_age = max(peak_age, age);
        sum += c.normal * dt;
        grasp.add(m, d, bodies, c, true, ctl.hold());
        peak_r = max(peak_r, std::hypot(rel[0], rel[1]));
        peak_z = max(peak_z, abs(rel[2]));
        peak_tilt = max(peak_tilt, std::hypot(rel[3], rel[4]) / rad);
        peak_yaw = max(peak_yaw, abs(rel[5]) / rad);
        drag = max(drag, abs(wire[10]));
        mx = max(mx, abs(wire[8]) / rad);
        // CSV: 40 Hz + every state transition. Load statistics are still
        // measured above at every physics step. All controller inputs and
        // outputs are recorded without decimation in the packet stream.
        if (tr.is_open() && (n == 1 || !(n % (bodies.hz / 40)) || ctl.states() != prev || ctl.done())) {
            tr << elapsed << ',' << ctl.state();
            for (auto v : {truth, sensor.q, ctl.cmd(), raw, ctl.f(), loads, rel})
                for (double a : v)
                    tr << ',' << a;
            for (double a : c.digits)
                tr << ',' << a;
            tr << ',' << c.distance << ',' << c.pad_depth << ',' << wire[8] << ',' << wire[10];
            for (int a = 0; a < 7; a++)
                tr << ',' << servo.enc->qpos[a];
            tr << '\n';
        }
        prev = ctl.states();
    }
    ctl.packets.finish();
    if (n < 1)
        throw std::runtime_error("controller did not start");
    grasp.write(score);
    score[60] = frames;
    double wall = std::chrono::duration<double>(Clock::now() - tick).count();
    std::ostringstream r;
    r << research::columns << ',' << study::extra_cols
      << ",servo_min,servo_clipped,servo_mm,servo_deg,servo_rad_s,extra_age,peak_r,peak_axial,peak_tilt,"
         "peak_yaw,line_peak_mz,twist_degrees"
      << ",wall_fz,wall_xy,wall_bend,wall_turn,fast_fz,fast_xy,fast_bend,fast_turn,lp_fz,lp_xy,lp_bend,"
         "lp_turn"
      << ",spike_s,fast_excess_s,normal_impulse_s,total_contact_s,max_single_n,initial_x,initial_y,"
         "initial_z,initial_tx,initial_ty,initial_yaw,bits_hi,bits_lo,min_before,min_through_center,min_"
         "through_hold,when_min,center_depth";
    KinematicAudit::columns(r);
    Bounds::columns(r);
    Tail::columns(r);
    Port::columns(r);
    Space::columns(r);
    ScanAudit::columns(r);
    Bars::columns(r);
    Obstacle::columns(r, "seat");
    Obstacle::columns(r, "tail");
    r << ",fall_at,stroke_at,declared,proof,stroke_bins,soft_edges";
    r << ",depart,reversed,reversal_s,search_deg,image_x,image_y";
    r << ",avg_adjust,max_adjust\n";
    r << std::setprecision(13) << a.id << ',' << a.policy << ',' << ctl.result() << ',' << n << ',' << n * dt
      << ',' << wall;
    ctl.write(r);
    r << ',' << truth[0] << ',' << truth[1] << ',' << -truth[2] << ',' << truth[3] / rad << ','
      << truth[4] / rad << ',' << truth[5] / rad;
    review.write(r);
    extra.write(r, ctl);
    r << ',' << servo.min_margin << ',' << servo.clipped << ',' << servo.peak_tracking << ','
      << servo.peak_tilt << ',' << servo.peak_vel << ',' << peak_age << ',' << peak_r << ',' << peak_z << ','
      << peak_tilt << ',' << peak_yaw << ',' << drag << ',' << mx;
    for (auto p : {fraw, ffast, fslow})
        for (int i = 0; i < 4; i++)
            r << ',' << p[i];
    r << ',' << excess << ',' << rapid << ',' << sum << ',' << time_load << ',' << coverage;
    for (int j = 0; j < 6; j++)
        r << ',' << pose0[j] / (j < 3 ? 1. : rad);
    r << ',' << (check >> 32) << ',' << (check & 0xffffffffULL) << ',' << before_edge << ',' << edge << ','
      << at_end << ',' << when << ',' << onset;
    audit.write(r);
    servo.bounds.write(r);
    if(scope.used)filter.time_stamp=-1.;
    Tail drift;
    drift.block.onset = block.onset;
    drift.follow(m, d, servo, cable, bodies, origin, socket, audit, space, positions, capacity, frames);
    score[60] = frames;
    drift.write(r);
    port.write(r, ctl);
    space.write(r);
    scan.write(r);
    bars.write(r);
    block.save(r);
    drift.block.save(r);
    const auto &h = ctl.instance;
    r << ',' << h.fall_at << ',' << h.stroke_at << ',' << h.declared << ',' << h.proof << ',' << h.stroke_bins
      << ',' << h.soft_edges;
    const auto &g = ctl.instance;
    r << ',' << g.cfg.depart << ',' << int(g.reversed) << ',' << g.reversal << ','
      << (g.begin < 0. ? 0. : g.swept - g.moved) << ',' << g.cfg.image_x << ',' << g.cfg.image_y;

    r << ',' << wrist.applied/n << ',' << wrist.max_change;
    return r.str();
}
} // namespace held
extern "C" int enter(mjModel *m, mjData *d, mjModel *mk, mjData *k, double *wire, const double *estimate,
                     const char *line, const float *v, int count, double *score, const char *path,
                     char *result, int size, double *positions, int capacity, const double *elbow) {
    try {
        if (count < 6 || count % 6 != 0)
            throw std::runtime_error("residuals");
        research::Trial a(line);
        std::vector<float> noise(v, v + count);
        auto table = held::attempt(m, d, mk, k, wire, estimate, a, noise, score, path, positions, capacity, elbow);
        if (int(table.size()) + 1 >= size)
            return -6;
        std::memcpy(result, table.c_str(), table.size() + 1);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(result, size, "%s", e.what());
        return -1;
    }
}
