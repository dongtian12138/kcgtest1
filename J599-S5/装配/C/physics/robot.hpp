// Seven-joint kinematics and commanded-velocity interface.
// Input to the servo is an encoded joint vector plus the policy target relative to approach.
// Dimensions: kg, mm, s, radians. Wrench returned in N and N mm.
#pragma once
#include "input.hpp"
#include <mujoco/mujoco.h>
namespace research {
using V3 = std::array<double, 3>;
using R3 = std::array<double, 9>;
inline V3 cross(const V3 &a, const V3 &b) {
    V3 c;
    mju_cross(c.data(), a.data(), b.data());
    return c;
}
inline V3 plus(const V3 &a, const V3 &b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 minus(const V3 &a, const V3 &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 scale(double s, const V3 &v) { return {s * v[0], s * v[1], s * v[2]}; }
inline V3 v3(const double *p) { return {p[0], p[1], p[2]}; }
inline R3 transpose(const R3 &a) { return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}; }
inline V3 map3(const R3 &r, const V3 &p) {
    V3 v;
    mju_mulMatVec3(v.data(), r.data(), p.data());
    return v;
}
inline R3 mm(const R3 &a, const R3 &b) {
    R3 r;
    mju_mulMatMat(r.data(), a.data(), b.data(), 3, 3, 3);
    return r;
}
inline R3 angles(double x, double y, double z) {
    double u = std::cos(x), v = std::sin(x), w = std::cos(y), p = std::sin(y), s = std::cos(z),
           t = std::sin(z);
    return {
        w * s, -w * t, p, u * t + v * p * s, u * s - v * p * t, -v * w, v * t - u * p * s, v * s + u * p * t,
        u * w};
}
inline V3 rotation_error(const R3 &target, const R3 &actual, double dt) {
    double q[4];
    V3 v;
    R3 relative = mm(target, transpose(actual));
    mju_mat2Quat(q, relative.data());
    mju_quat2Vel(v.data(), q, dt);
    return v;
}
struct Pose {
    R3 r;
    V3 p;
    V3 apply(V3 x) const { return plus(map3(r, x), p); }
    Pose inverse() const {
        R3 T = transpose(r);
        return {T, scale(-1., map3(T, p))};
    }
    Pose operator*(const Pose &x) const { return {mm(r, x.r), apply(x.p)}; }
    Vec values() const {
        return {p[0],
                p[1],
                p[2],
                std::atan2(-r[5], r[8]),
                std::asin(connector::clip(r[2], 1.)),
                std::atan2(-r[1], r[0])};
    }
    static Pose body(const mjData *d, int id) {
        Pose p{};
        p.p = v3(d->xpos + 3 * id);
        std::copy_n(d->xmat + 9 * id, 9, p.r.begin());
        return p;
    }
    static Pose from(const Vec &v) { return {angles(v[3], v[4], v[5]), {v[0], v[1], v[2]}}; }
};
inline double numeric(const mjModel *m, const char *name, double fallback) {
    int i = mj_name2id(m, mjOBJ_NUMERIC, name);
    return i < 0 ? fallback : m->numeric_data[m->numeric_adr[i]];
}
} // namespace research
#include "limits.hpp"
namespace research {
struct Servo {
    Bounds bounds;
    double motor_rate=.075;
    double previous_goal=0.,plus_gain=0.,minus_gain=0.;
    const mjModel *m;
    mjData *enc;
    int hand, tool;
    double dt, step;
    Pose home{}, absolute{}, wrist{}, target{};
    double peak_vel = 0, peak_tracking = 0, peak_tilt = 0, min_margin = 1000., peak_err = 0;
    int clipped = 0;
    explicit Servo(const mjModel *model, mjData *k, const mjData *d) : m(model), enc(k) {
        bounds.enabled = true;
        hand = mj_name2id(m, mjOBJ_BODY, "frozen_hand");
        tool = mj_name2id(m, mjOBJ_BODY, "instrumented_tool");
        dt = m->opt.timestep;
        step = numeric(m, "encoder_rad", 1.e-6);
        mj_resetDataKeyframe(m, enc, 0);
        read(d->qpos);
        home = absolute;
        target = home;
    }
    void read(const double *q) {
        for (int j = 0; j < 7; j++)
            enc->qpos[j] = quant(q[j], step);
        mj_kinematics(m, enc);
        mj_comPos(m, enc);
        absolute = Pose::body(enc, tool);
        wrist = Pose::body(enc, hand);
    }
    void feedforward(double *command) {
        // Low-speed gravity term from encoded angles and the nominal mass model only.
        // The kinematic twin has no passive spring coordinates. Ignore Coriolis terms.
        mju_zero(enc->qvel, m->nv);
        mj_comVel(m, enc);
        mj_rne(m, enc, 0, command);
    }
    Vec observation() const { return (home.inverse() * absolute).values(); }
    Vec load(const double *w, const Trial &a) const {
        // Reconstruct the signed wrist wrench in world axes from encoder orientation.
        V3 force = scale(-.001, map3(wrist.r, v3(w)));
        V3 torque = scale(-.001, map3(wrist.r, v3(w + 3)));
        const V3 g = scale(.001, v3(m->opt.gravity));
        for (int id : {hand, tool}) {
            const auto &pose = id == hand ? wrist : absolute;
            const V3 weight = scale(m->body_mass[id], g);
            torque = minus(torque, cross(minus(pose.apply(v3(m->body_ipos + 3 * id)), wrist.p), weight));
            force = minus(force, weight);
        }
        // Transport torque to the nominal mating face. Lever error is an optional perturbation.
        V3 lever = plus(minus(absolute.p, wrist.p), map3(home.r, {0., 0., a.offset_sensor}));
        torque = minus(torque, cross(lever, force));
        auto correction = mm(angles(a.txbias * rad, a.tybias * rad, a.tzbias * rad), transpose(home.r));
        const auto F = map3(correction, force), M = map3(correction, torque);
        return {F[0], F[1], F[2], M[0], M[1], M[2]};
    }
    bool update(double *command, const Vec &move) {
        Pose next = home * Pose::from(move);
        const V3 error = minus(target.p, absolute.p), rot = rotation_error(target.r, absolute.r, 1.);
        V3 v = plus(scale(1. / dt, minus(next.p, target.p)), scale(1., error));
        V3 omega = plus(rotation_error(next.r, target.r, dt), scale(1., rot));
        peak_tracking = std::max(peak_tracking, mju_norm3(error.data()));
        peak_tilt = std::max(peak_tilt, mju_norm3(rot.data()) / rad);
        bounds.apply(v, omega, home.r);
        target = next;
        // Same 50 mm angular characteristic length and 0.5 mm DLS damping as the old entry solver.
        double J[42], A[36], s[6], dq[7],
            b[6] = {v[0], v[1], v[2], 50 * omega[0], 50 * omega[1], 50 * omega[2]};
        mj_jac(m, enc, J, J + 21, absolute.p.data(), tool);
        for (int j = 21; j < 42; j++)
            J[j] *= 50.;
        mju_mulMatMatT(A, J, J, 6, 7, 6);
        for (int i = 0; i < 6; i++)
            A[7 * i] += .25;
        if (mju_cholFactor(A, 6, 1.e-12) != 6)
            return false;
        // Feed joint 3 in the damped null space. This steers the seventh
        // joint away from its travel stop without changing Cartesian targets.
        const double dw=(move[5]-previous_goal)/dt*(move[5]>=0.?plus_gain:minus_gain);
        previous_goal=move[5];
        double rhs[6];
        for(int i=0;i<6;++i)rhs[i]=b[i]-J[7*i+2]*dw;
        mju_cholSolve(s, A, rhs, 6);
        mju_mulMatTVec(dq, J, s, 6, 7);
        dq[2]+=dw;
        const double *limits = m->numeric_data + m->numeric_adr[mj_name2id(m, mjOBJ_NUMERIC, "soft_rad")];
        for (int i = 0; i < 7; i++) {
            if(motor_rate>0. && std::abs(dq[i])>motor_rate)
                clipped++;
            if(motor_rate>0.)dq[i]=connector::clip(dq[i],motor_rate);
            peak_vel = std::max(peak_vel, std::abs(dq[i]));
            command[i] += dt * dq[i];
            min_margin = std::min({min_margin, (std::min(command[i], enc->qpos[i]) - limits[2 * i]) / rad,
                                   (limits[2 * i + 1] - std::max(command[i], enc->qpos[i])) / rad});
        }
        double result[6];
        mju_mulMatVec(result, J, dq, 6, 7);
        for (int i = 0; i < 6; i++)
            peak_err = std::max(peak_err, std::abs(b[i] - result[i]));
        return min_margin > 0.;
    }
};
} // namespace research
