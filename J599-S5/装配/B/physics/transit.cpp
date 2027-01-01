#include "digit_meter.hpp"
// Free-space/dry-lift controller. This file has no device interfaces.
#include "contact.hpp"
namespace held {
struct Grasp {
    std::array<double, 4> home{{1.222, .669, .574, .668}};
    std::array<double, 4> request = home;
    double max_gap = 0.;
    int samples = 0;
    void update(mjData *d, double t, int kind, double qr, double ur, double desired) {
        const int active[4] = {7, 9, 13, 18};
        bool all = true;
        for (int f = 0; f < 4; f++) {
            double q = quant(d->qpos[active[f]], qr);
            if (f > 0 && t >= .095) {
                if (kind == 1)
                    request[f] = min(home[f] + .054, request[f] + .09 / 240.);
                else {
                    double gap = request[f] - q;
                    double v = (q - home[f] < .035 && gap < .0024) ? .09 : .037;
                    request[f] = std::clamp(
                        request[f] + std::clamp((desired - gap) * 28. / 240., -.03 / 240., v / 240.), home[f],
                        home[f] + .066);
                }
            }
            d->ctrl[7 + f] = quant(request[f], ur);
            if (!f)
                continue;
            double gap = d->ctrl[7 + f] - q;
            if (gap < .002 || gap > (kind==3?desired+.002:.009) || q - home[f] < .034 || q - home[f] > .061)
                all = false;
            max_gap = max(max_gap, abs(gap));
        }
        samples = all ? samples + 1 : 0;
    }
};
// Static nominal compensation. Gripper and plug state here are encoder/tare estimates.
// The load fraction is scheduled, never inferred from simulated contacts.
inline void gravity(Servo &arm, mjData *d, double fraction) {
    arm.feedforward(d->qfrc_applied);
    if (fraction == 1.)
        return;
    double force[3];
    for (int i = 0; i < 3; i++)
        force[i] = (1. - fraction) * arm.m->body_mass[arm.tool] * arm.m->opt.gravity[i];
    mj_applyFT(arm.m, arm.enc, force, nullptr, arm.enc->xipos + 3 * arm.tool, arm.tool, d->qfrc_applied);
}
int pass(mjModel *m, mjData *d, mjModel *mk, mjData *k, double *wire, const double *settings, double *output,
         double *trace, int limit) {
    Topology sys(m);
    if (mk->nv != 7 || mk->nkey != 1 || sys.wrist != mj_name2id(mk, mjOBJ_BODY, "frozen_hand"))
        throw std::runtime_error("controller model mismatch");
    Servo arm(mk, k, d);
    Grasp grip;
    Tether cable(wire);
    Scores score;
    double before = d->time, effort = 0., released = 0., lowest = 1.e9;
    const double plane = d->mocap_pos[5];
    const double initial_z = d->qpos[23];
    const int count = static_cast<int>(std::lround(settings[0] * sys.hz));
    const int closing = static_cast<int>(settings[1]);
    if(closing==3)std::copy_n(d->ctrl+7,4,grip.request.data());
    const double intro = settings[2], post = settings[3];
    if (count < 1 || trace == nullptr || limit < 0)
        throw std::runtime_error("invalid segment");
    const double *goal = settings + 4;
    const double T = count * sys.dt;
    double beg[7];
    std::copy_n(d->ctrl, 7, beg);
    const double *soft = mk->numeric_data + mk->numeric_adr[mj_name2id(mk, mjOBJ_NUMERIC, "soft_rad")];
    int exported = 0;
    double margin = 1.e6, peak = 0., maxTorque = 0., maxspeed = 0., last5 = 0.;
    for (int i = 0; i < count; i++) {
        double u = (i + 1.) / count, v = i * sys.dt;
        double factor = u * u * u * (10. + u * (-15. + 6. * u)),
               speed = 30. * u * u * (1. - u) * (1. - u) / T;
        arm.read(d->qpos);
        double x = std::clamp(v / .45, 0., 1.);
        gravity(arm, d, intro + (post - intro) * (x * x * (3. - 2. * x)));
        for (int j = 0; j < 7; j++) {
            double delta = goal[j] - beg[j];
            const double target = beg[j] + factor * delta;
            const double kd = -m->actuator_biasprm[10 * j + 2] / m->actuator_gainprm[10 * j];
            d->ctrl[j] = target + kd * speed * delta;
            margin = min({margin, (min(arm.enc->qpos[j], d->ctrl[j]) - soft[2 * j]) / rad,
                          (soft[2 * j + 1] - max(arm.enc->qpos[j], d->ctrl[j])) / rad});
            peak = max(peak, abs(target - arm.enc->qpos[j]));
            maxspeed = max(maxspeed, abs(speed * delta));
        }
        if (closing && i % (sys.hz / 240) == 0)
            grip.update(d, v, closing, settings[11], settings[12], settings[13]);
        mj_kinematics(m, d);
        const auto h = Pose::body(d, sys.tool);
        cable.apply(m, d, sys, h);
        maxTorque = max(maxTorque, abs(wire[10]));
        const bool collect = (limit >= count || i % (sys.hz / 20) == 0 || i + 1 == count) && exported < limit;
        if (collect) {
            double *r = trace + exported * 44;
            // All columns refer to the start of this integration interval.
            r[0] = d->time;
            std::copy_n(d->qpos, 30, r + 1);
        }
        coupling::advance(m,d);
        cable.observe(m,d,sys);
        if (d->time < before + (i + .99) * sys.dt)
            return -5;
        const Contact c(m, d, sys);
        j35meter::sample(m,d,sys.tip.data(),sys.tool,sys.ring,sys.shell,0);
        score.add(m, d, sys, c, settings[14] > .5, i >= count - sys.hz / 5);
        if (i >= count - sys.hz / 10)
            last5 = max(last5, abs(d->qvel[5]));
        for (int j = 0; j < 7; j++)
            effort = max(effort, abs(d->actuator_force[j] + d->qfrc_applied[j]) * 1.e-6);
        if (h.p[2] - initial_z > 2.)
            released = max(released, c.table);
        lowest = min(lowest, h.p[2] - plane);
        if (collect) {
            double *r = trace + exported * 44;
            std::copy_n(c.digits.begin(), 3, r + 31);
            r[34] = c.table;
            r[35] = wire[8];
            r[36] = wire[10];
            r[37] = c.pad_depth;
            std::copy_n(d->sensordata, 6, r + 38);
            exported++;
        }
        if (margin < -.02)
            return -7;
    }
    int j = score.write(output);
    output[j++] = margin;
    output[j++] = peak;
    output[j++] = grip.samples;
    output[j++] = grip.max_gap;
    output[j++] = maxspeed;
    output[j++] = maxTorque;
    output[j++] = last5;
    output[j++] = exported;
    output[j++] = effort;
    output[j++] = released;
    output[j++] = lowest;
    return j;
}
} // namespace held
extern "C" int transfer(mjModel *m, mjData *d, mjModel *mk, mjData *k, double *wire, const double *settings,
                        double *output, double *trace, int limit) {
    try {
        return held::pass(m, d, mk, k, wire, settings, output, trace, limit);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "transfer: %s\n", e.what());
        return -2;
    }
}
