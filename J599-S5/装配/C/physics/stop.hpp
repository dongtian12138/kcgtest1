// Offline environmental fault. Units mm, s, kg, N, N mm.
// This object's true pose and the added load never enter the Search interface.
#pragma once
#include "contact.hpp"
namespace held {
struct Obstacle {
    double onset, stiffness;
    double active = 0., peak = 0., pressure = 0., when = -1., amount = 0., first_depth = 0.;
    double z = 0., maximum = 0., last = 0., integrated = 0.;
    V3 direction{};
    Obstacle(double start, double k) : onset(start), stiffness(k) {}
    void apply(const mjModel *m, mjData *d, const Topology &b, const Pose &origin, const Pose &part,
               double time) {
        z = -(origin.inverse() * part).p[2];
        const auto compression = z - onset;
        maximum = max(maximum, compression);
        last = 0.;
        if (compression <= 0.)
            return;
        const int id = m->body_jntadr[b.tool];
        if (id < 0 || m->jnt_type[id] != mjJNT_FREE)
            throw std::runtime_error("obstacle expected a free connector");
        direction = map3(origin.r, V3{0, 0, 1});
        V3 speed = v3(d->qvel + m->jnt_dofadr[id]);
        const double advance = -mju_dot3(direction.data(), speed.data());
        last = stiffness * compression + .025 * max(0., advance);
        V3 add = scale(1000. * last, direction);
        V3 lever = minus(part.p, v3(d->xipos + 3 * b.tool));
        V3 spin = cross(lever, add);
        auto ext = d->xfrc_applied + 6 * b.tool;
        for (int j = 0; j < 3; j++) {
            ext[j] += add[j];
            ext[j + 3] += spin[j];
        }
        if (when < 0.) {
            when = time;
            first_depth = z;
        }
        active += b.dt;
        pressure += (last > .05 ? b.dt : 0.);
        if (last > peak) {
            peak = last;
            amount = time;
        }
        integrated += last * b.dt;
    }
    void score(Contact &c) const {
        if (last <= 0.)
            return;
        c.f = plus(c.f, scale(last, direction));
        // The point of application is exactly the reference for c.moment.
        c.normal += last;
        c.single = max(c.single, last);
        c.socket++;
    }
    template <class O> static void columns(O &s, const std::string &key) {
        for (auto name :
             {"first", "depth", "peak", "at", "active", "press", "impulse", "compression", "last"})
            s << "," << key << "_" << name;
    }
    template <class O> void save(O &s) const {
        for (double v : {when, first_depth, peak, amount, active, pressure, integrated, maximum, last})
            s << "," << v;
    }
};
} // namespace held
