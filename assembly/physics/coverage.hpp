// Read-only. The control object is passed as const and does not own this type.
// Values are sampled after mj_step and refer to the pre-step contact solution.
#pragma once
#include <bitset>
namespace held {
struct ScanAudit {
    std::bitset<3600> touched{}, swept{};
    double force_sum = 0., forced = 0., total = 0., pre = 0., post = 0.;
    double peak = 0., rise = -1., pass15 = -1., pass85 = -1.;
    double initial = 0., last = 0., angle = 0., min = 1.e6, max = -1.e6;
    double chord = 0., r_start = -1., r_event = -1., theta_event = -1.e6;
    double at_event = -1., at_rest = -1., coast = 0., turn_force = 0.;
    double time_rest = 0., time_press = 0., brace = 0., source_mz = 0.;
    double max_key = 0.;
    bool initialized = false;
    int gravity = 0;
    int slot(double q) const {
        int j = int(std::floor((q / rad) * 10.));
        return ((j % 3600) + 3600) % 3600;
    }
    void add(Mode prior, const Engine &driver, const Vec &real, const Vec &reaction, const Vec &raw,
             double dt, int n) {
        const double t = n * dt;
        if (!initialized) {
            initial = last = real[5];
            initialized = true;
        }
        angle += std::remainder(real[5] - last, 360. * rad);
        last = real[5];
        const double s = std::hypot(std::sin(real[3]), std::sin(real[4]));
        const double lower = -real[2] - .76201 - 18.84 * s;
        if (lower > .15 && pass15 < 0.)
            pass15 = t;
        if (lower > .85 && pass85 < 0.)
            pass85 = t;
        max_key = std::max(max_key, lower);
        const double eccentric = std::hypot(real[0], real[1]);
        if (prior == Mode::Seek) {
            if (r_start < 0.)
                r_start = eccentric;
            min = std::min(min, angle / rad);
            max = std::max(max, angle / rad);
            const int at = slot(real[5]);
            swept.set(at);
            if (reaction[2] > .01) {
                touched.set(at);
                forced += dt;
            }
            force_sum += reaction[2] * dt;
            peak = std::max(peak, reaction[2]);
            turn_force = std::max(turn_force, std::abs(reaction[5]));
            source_mz = std::max(source_mz, std::abs(raw[5]));
            total += dt;
        }
        const auto &state = driver.instance;
        if (state.declared > 0. && at_event < 0.) {
            theta_event = real[5] / rad;
            at_event = t;
            chord = angle;
            r_event = eccentric;
            pre = -real[2];
            post = pre;
            brace = reaction[2];
        }
        if (at_event >= 0.) {
            if (at_rest < 0. && std::abs(state.spin) < .001 * rad) {
                at_rest = t;
                coast = std::abs(angle - chord) / rad;
                post = -real[2];
                time_rest = t - at_event;
            }
            if (rise < 0. && state.proof)
                rise = t;
        }
    }
    template <class T> static void columns(T &r) {
        r << ",swept_bins,pressed_bins,swept_time,pressed_time,scan_reaction,scan_peak,scan_turn,scan_raw_mz";
        r << ",angle_min,angle_max,scan_initial_r,trigger_r,trigger_yaw,trigger_t,trigger_depth,trigger_"
             "reaction";
        r << ",brake_t,brake_s,coast_deg,brake_depth,yield_t,clear_15_t,clear_85_t,deep_front";
    }
    template <class T> void write(T &r) const {
        r << ',' << swept.count() << ',' << touched.count() << ',' << total << ',' << forced;
        for (double v : {total > 0. ? force_sum / total : 0.,
                         peak,
                         turn_force,
                         source_mz,
                         min,
                         max,
                         r_start,
                         r_event,
                         theta_event,
                         at_event,
                         pre,
                         brace,
                         at_rest,
                         time_rest,
                         coast,
                         post,
                         rise,
                         pass15,
                         pass85,
                         max_key})
            r << ',' << v;
    }
};
} // namespace held
