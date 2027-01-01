#pragma once
#include "capture.hpp"
namespace study {
using namespace research;
inline int factor(const Trial &a, double dt) {
    const double ratio = 1. / (240. * dt);
    int k = int(std::lround(ratio));
    if (k < 1 || std::abs(ratio - k) > 1.e-9 || std::abs(a.cadence - 1. / 240.) > 1.e-10 || !a.average)
        throw std::runtime_error("requires 240 Hz observations computed over a full block");
    return k;
}
inline connector::Settings config(const Trial &a, double dt) {
    connector::Settings c;
    c.arc = a.span;
    c.reserve = a.travel;
    c.goal = a.goal;
    c.seconds = a.budget;
    c.speed_deg_s = a.yaw_speed;
    static_cast<connector::Tuning&>(c)=static_cast<const connector::Tuning&>(a);
    c.dt = dt;
    c.mm = a.quant;
    c.angle = a.tq * rad;
    c.image_x = a.image_x;
    c.image_y = a.image_y;
    using S = connector::Settings;
    if (a.policy == "window")
        return c;
    if (a.policy == "inset") {
        c.feel = S::Inset;
        return c;
    }
    // For the dressed workcell the tail comes from the negative-y
    // side. Explore the unwinding side first. Both legs remain available.
    c.depart = a.policy == "sweep" ? -1 : 1;
    if (a.policy == "sweep" || a.policy == "reverse")
        c.feel = S::TorqueReturn;
    else if (a.policy == "wait")
        c.feel = S::Wait;
    else if (a.policy == "level")
        c.feel = S::FixedHeight;
    else if (a.policy != "press")
        throw std::runtime_error("Unknown policy");
    return c;
}
struct Engine {
    Capture packets;
    connector::GraspGuard fingers;
    const int stride;
    connector::Search instance;
    Vec last{}, command{};
    int inner = 0, updates = 0, phase = 0;
    Engine(const Trial &a, double dt) : stride(factor(a, dt)), instance(config(a, dt * stride)) {}
    void step(const Vec &q, const Vec &f, double age, const connector::Three& drives) {
        if (++inner % stride == 0) {
            connector::Sample received{q, f, age, updates++, true};
            instance.step(received);
            fingers.observe(instance,drives);
            packets.add(received,instance,drives,fingers.command);
            last = command;
            phase = 0;
        }
        if (++phase >= stride) {
            command = instance.cmd;
            return;
        }
        const double p = double(phase) / stride;
        for (int j = 0; j < 6; j++)
            command[j] = last[j] + p * (instance.cmd[j] - last[j]);
    }
    void stop(const char *message) { instance.stop(message); }
    bool done() const { return instance.done(); }
    bool hold() const { return instance.mode == connector::Mode::Hold; }
    const Vec &cmd() const { return command; }
    const Vec &f() const { return instance.obs.filtered; }
    const Vec &guard() const { return instance.obs.guard; }
    const char *state() const {
        static constexpr const char *names[] = {"air",  "land",   "lift", "center", "reload",
                                                "seek", "verify", "hold", "end", "unstick"};
        return names[static_cast<int>(instance.mode)];
    }
    const char *result() const { return instance.result; }
    int states() const { return instance.changes; }
    template <typename Output> void write(Output &o) const {
        const auto &a = instance;
        o << ',' << a.first << ',' << a.begin << ',' << a.detected << ',' << (a.begin >= 0.) << ','
          << states() << ",0," << a.swept << ',' << a.most;
    }
};
} // namespace study
