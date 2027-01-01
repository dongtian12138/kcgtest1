// Post hoc kinematic diagnostics, fixed-start tool axes. No control use.
// A 50 ms finite difference describes net travel, not the maximum instantaneous rate.
#pragma once
#include <sstream>
namespace held {
struct KinematicAudit {
    std::array<double, 4> limit{{.15, .30, .002, .50}};
    struct Row {
        double peak = 0., over = 0., streak = 0., longest = 0., at = 0., filtered = 0., shelf = 0.;
        int phase = 0;
    };
    struct Window {
        double z = 0., xy = 0., tilt = 0., yaw = 0., s = 0.;
    };
    std::array<Window, 5> segments{};
    std::array<Row, 4> report{};
    Vec prev{};
    std::vector<Vec> memory;
    const int k;
    explicit KinematicAudit(int hz) : memory(hz / 20), k(hz / 20) {}
    using Four = std::array<double, 4>;
    static Four rate(const Vec &a, const Vec &b, double delta) {
        return Four{{std::hypot(a[0] - b[0], a[1] - b[1]) / delta, std::abs(a[2] - b[2]) / delta,
                     std::hypot(a[3] - b[3], a[4] - b[4]) / delta,
                     std::abs(a[5] - b[5]) / (research::rad * delta)}};
    }
    void observe(const Vec &pose, int seq, int stage, double dt, bool in_contact) {
        Window &w = segments.at(stage);
        w.s += dt;
        const auto point = seq % k;
        if (seq) {
            Four inst = rate(pose, prev, dt);
            Four slow = seq >= k ? rate(pose, memory[point], k * dt) : Four{};
            w.xy = std::max(w.xy, inst[0]);
            w.z = std::max(w.z, inst[1]);
            w.tilt = std::max(w.tilt, inst[2]);
            w.yaw = std::max(w.yaw, inst[3]);
            for (int j = 0; j < 4; j++) {
                Row &v = report[j];
                if (inst[j] > v.peak) {
                    v.peak = inst[j];
                    v.phase = stage;
                    v.at = seq * dt;
                }
                if (inst[j] > limit[j] + 1.e-8) {
                    v.over += dt;
                    v.streak += dt;
                    v.longest = std::max(v.longest, v.streak);
                } else
                    v.streak = 0.;
                if (in_contact)
                    v.shelf = std::max(v.shelf, inst[j]);
                v.filtered = std::max(v.filtered, slow[j]);
            }
        }
        prev = memory[point] = pose;
    }
    template <typename Output> static void columns(Output &o) {
        for (auto s : {"xy", "z", "tilt", "yaw"})
            for (auto tail : {"peak", "over", "longest", "at", "stage", "while_touch", "net50"})
                o << ",actual_" << s << "_" << tail;
        for (auto s : {"approach", "follow", "search", "center", "hold"})
            for (auto k : {"xy", "z", "tilt", "yaw", "duration"})
                o << "," << s << "_max_" << k;
    }
    template <typename Output> void write(Output &o) const {
        for (auto &x : report)
            o << ',' << x.peak << ',' << x.over << ',' << x.longest << ',' << x.at << ',' << x.phase << ','
              << x.shelf << ',' << x.filtered;
        for (auto &w : segments)
            o << ',' << w.xy << ',' << w.z << ',' << w.tilt << ',' << w.yaw << ',' << w.s;
    }
};
} // namespace held
