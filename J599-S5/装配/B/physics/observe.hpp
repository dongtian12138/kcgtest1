// Simulation-only adapter. Do not let the control path see the offline signals.
#pragma once
#include "contact.hpp"
#include "measurement.hpp"
#include "tail.hpp"
namespace held {
using Mode = connector::Mode;
struct Port {
    Trial trial;
    const bool coarse;
    std::array<double, 10> peaks{}, seconds{};
    double change = 0., peak = 0., hit_or_release = -1000., since = -1., count = 0., in_contact = 0.;
    int peak_stage = -1, releases = 0, crossings = 0, changes = 0;
    Vec prev{};
    bool loaded = false;
    explicit Port(const Trial &a) : trial(a), coarse(a.policy.find("packet_") == 0) {
        if (coarse)
            trial.policy = a.policy.substr(7);
    }
    static int phase(Mode mode) {
        if (mode == Mode::Air)
            return 0;
        if (mode == Mode::Center)
            return 3;
        if (mode == Mode::Hold)
            return 4;
        return mode == Mode::Seek ? 2 : 1;
    }
    void observe(Sensor &s, int n) {
        if ((n + 1) % s.cadence != 0)
            return;
        if (coarse) {
            // The delayed causal average is rounded once more at the 240 Hz
            // output port: no access to sub-bin values due to oversampling.
            for (int i = 0; i < 6; i++) {
                const double q = i < 3 ? trial.ft_force_res : trial.ft_torque_res;
                if (q <= 0.)
                    throw std::runtime_error("invalid packet step");
                double v = quant(s.measured[i], q);
                change = max(change, abs(s.measured[i] - v) / q);
                if (v != s.measured[i])
                    ++changes;
                s.measured[i] = v;
            }
        }
    }
    // The following functions only write retrospective diagnosis.
    void report(const Vec &travel, Mode stage, const Contact &f, double dt) {
        bool on = f.normal > .001;
        if (loaded && !on) {
            hit_or_release = count * dt;
            ++releases;
        }
        loaded = on;
        const int j = int(stage);
        seconds.at(j) += dt;
        if (count) {
            auto rates = KinematicAudit::rate(travel, prev, dt);
            double xy = rates.at(0);
            peaks.at(j) = max(peaks.at(j), xy);
            if (xy > .150001)
                ++crossings;
            if (xy > peak) {
                peak = xy;
                peak_stage = j;
                since = (hit_or_release < 0. ? -1. : count * dt - hit_or_release);
                in_contact = on;
            }
        }
        ++count;
        prev = travel;
    }
    template <class S> static void columns(S &o) {
        o << ",updates,direct,witness,side1,side2,port,round_delta,changes,release_count,xy_stage,xy_"
             "since,xy_contact,xy_ticks";
        for (auto k : {"air", "land", "lift", "center", "reload", "seek", "verify", "hold", "end", "unstick"})
            o << ",small_v_" << k << ",small_t_" << k;
    }
    template <class S> void write(S &o, const Engine &u) const {
        auto &m = u.instance;
        o << ',' << u.updates << ',' << m.direct << ',' << m.witness << ',' << m.center.width[0] << ','
          << m.center.width[1] << ',' << coarse << ',' << change << ',' << changes << ',' << releases << ','
          << peak_stage << ',' << since << ',' << in_contact << ',' << crossings;
        for (int i = 0; i < 10; i++)
            o << ',' << peaks.at(i) << ',' << seconds.at(i);
    }
};
} // namespace held
