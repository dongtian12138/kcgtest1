#include "digit_meter.hpp"
// The original row is closed before this audit. Keep every actuator target at
// its last transmitted value, then integrate another 0.50 s. This is a simulated
// holding response, not a model of the drive's safety stop or a recovery policy.
#pragma once
#include "extra.hpp"
#include "stop.hpp"
namespace held {
struct Tail {
    Obstacle block{1.e6, 10.};
    std::array<double, 4> last{}, total{}, post{}, force{};
    Vec final{};
    double back = 0., into = 0., lateral = 0., turn = 0., max_load = 0., burst = 0., twist = 0.;
    double depth_low = 1.e6, depth_high = -1.e6, max_total_nm = 0.;
    Scores extra{};
    static void keep(std::array<double, 4> &a, const std::array<double, 4> &b) {
        for (int k = 0; k < 4; k++)
            a[k] = std::max(a[k], b[k]);
    }
    void follow(mjModel *m, mjData *d, Servo &servo, Tether &cable, const Topology &bodies,
                const Pose &origin, const Pose &socket, const KinematicAudit &audit, Space &space,
                double* frames, int capacity, int& n) {
        const double dt = bodies.dt, t0 = d->time;
        mj_kinematics(m, d);
        const Pose at = Pose::body(d, bodies.tool);
        auto prev = (origin.inverse() * at).values();
        last = KinematicAudit::rate(prev, audit.prev, dt);
        for (int k = 0; k < 4; k++)
            total[k] = max(last[k], audit.report[k].peak);
        auto q0 = (socket.inverse() * at).values();
        space.add(socket.inverse() * at, d->qpos[28], dt);
        for (int j = 0; j < bodies.hz / 2; j++) {
            if (capacity) {
                if(n>=capacity)throw std::runtime_error("post trajectory capacity");
                double* v=frames+31*n++;
                v[0]=d->time;std::copy_n(d->qpos,m->nq,v+1);
            }
            servo.read(d->qpos);
            servo.feedforward(d->qfrc_applied);
            mj_kinematics(m, d);
            const Pose body = Pose::body(d, bodies.tool);
            cable.apply(m, d, bodies, body);
            block.apply(m, d, bodies, socket, body, j * dt);
            coupling::advance(m,d);
        cable.observe(m,d,bodies);
            if (abs(d->time - (t0 + (j + 1) * dt)) > 1.e-7)
                throw std::runtime_error("unstable post-stop");
            Contact c(m, d, bodies);
            j35meter::sample(m,d,bodies.tip.data(),bodies.tool,bodies.ring,bodies.shell,1);
            block.score(c);
            auto f = c.local(socket);
            keep(force, {abs(f[2]), std::hypot(f[0], f[1]), std::hypot(f[3], f[4]), abs(f[5])});
            max_load = max(max_load, c.normal);
            if (connector::Monitor::overload(f))
                burst += dt;
            for (int i = 0; i < 7; i++)
                max_total_nm = max(max_total_nm, 1.e-6 * abs(d->qfrc_actuator[i] + d->qfrc_applied[i]));
            extra.add(m, d, bodies, c, true, true);
            twist = max(twist, abs(cable.y[8]) / rad);
            mj_kinematics(m, d);
            auto b = Pose::body(d, bodies.tool);
            auto move = (origin.inverse() * b).values();
            keep(post, KinematicAudit::rate(move, prev, dt));
            prev = move;
            final = (socket.inverse() * b).values();
            space.add(socket.inverse() * b, d->qpos[28], dt);
            auto delta = (at.inverse() * b).values();
            lateral = max(lateral, std::hypot(delta[0], delta[1]));
            turn = max(turn, abs(delta[5]) / rad);
            back = max(back, final[2] - q0[2]);
            into = max(into, q0[2] - final[2]);
            depth_low = min(depth_low, -final[2]);
            depth_high = max(depth_high, -final[2]);
        }
    }
    template <class Output> static void columns(Output &o) {
        for (auto a : {"last_rate", "rate_full", "post_rate"})
            for (auto b : {"xy", "z", "tilt", "yaw"})
                o << ',' << a << '_' << b;
        for (auto a : {"fz", "xy", "bend", "turn"})
            o << ",post_peak_" << a;
        o << ",post_back,post_into,post_lateral,post_spin,post_normal,post_excess,post_twist,post_min,"
             "post_max,post_tau";
        o << ",post_pad_um,post_gap,post_rod_um,post_problem,post_finger_min";
        for (auto a : {"x", "y", "depth", "tx", "ty", "yaw"})
            o << ",post_" << a;
    }
    template <class Output> void write(Output &o) const {
        for (auto &a : {last, total, post, force})
            for (double v : a)
                o << ',' << v;
        for (double a : {back, into, lateral, turn, max_load, burst, twist, depth_low, depth_high,
                         max_total_nm, extra.pad, extra.longest, extra.rod})
            o << ',' << a;
        o << ',' << (extra.warnings + extra.actuator + extra.unexpected + extra.bad + extra.ontable);
        o << ',' << min3(extra.normals) / extra.steps;
        for (int i = 0; i < 6; i++)
            o << ',' << final[i] * (i < 3 ? (i == 2 ? -1. : 1.) : 1. / rad);
    }
};
} // namespace held
