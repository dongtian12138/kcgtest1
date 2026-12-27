// Numerical experiment. ±X and ±Y touch the circular pilot, one axis at a time.
// The mean of two *commanded* endpoints is only a target. Force threshold,
// compliance and friction can move the estimated centre. There is no fine pose input.
#pragma once
#include "monitor.hpp"
namespace connector {
struct Center {
    Six start{}, middle{}, width{};
    int axis = 0, leg = 0;
    double plus = 0., time = 0., pause = .18, depth = 0., path = 0.;
    void begin(const Six &target, double d) {
        *this = Center{};
        start = middle = target;
        depth = d;
    }
    bool done() const { return axis == 2; }
    const char *advance(const Monitor &m, const Six &measured, const Six &cmd, double d, Six &v) {
        if (std::abs(d - depth) > .16 || exceeds(std::abs(m.axial()),m.bounds.probe_z))
            return "LOST_DEPTH";
        const double dt = m.dt;
        if (pause > 0.) {
            pause -= dt;
            return nullptr;
        }
        const double speed=m.bounds.probe_rate,edge=m.bounds.probe_n;
        const int j = axis;
        if (leg != 2) {
            const int sign = leg == 0 ? 1 : -1;
            const double reaction = -sign * m.filtered[j];
            if (std::abs(cmd[j] - start[j]) > .38)
                return "UNSUPPORTED";
            time = reaction > edge ? time + dt : 0.;
            if (time >= .012 || reaction > 1.5 * edge) {
                if (leg == 0)
                    plus = cmd[j];
                else {
                    width[j] = plus - cmd[j];
                    if (width[j] < .03 || width[j] > .42)
                        return "WIDTH";
                    middle[j] = (plus + cmd[j]) * .5;
                }
                ++leg;
                time = 0.;
            } else
                v[j] = sign * speed * std::clamp(1.4 - reaction / edge, .12, 1.);
        } else {
            const double delta = middle[j] - cmd[j];
            v[j] = clip(delta / dt, speed);
            time = std::abs(delta) <= dt * speed && std::abs(measured[j] - middle[j]) <= .14 ? time + dt : 0.;
            if (time >= .18) {
                leg = 0;
                time = 0.;
                pause = .06;
                ++axis;
            }
        }
        path += std::abs(v[j]) * dt;
        return nullptr;
    }
};
} // namespace connector
