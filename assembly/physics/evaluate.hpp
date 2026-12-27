#pragma once
#include "audit.hpp"
#include "input.hpp"
namespace research {
struct Supervisor {
    geometry::Evaluation geometry;
    geometry::Bounds partial, early;
    int contact_ticks = 0, contacts = 0, unexpected = 0, hold_count = 0, partial_frames = 0, raw_samples = 0;
    double maxz = -1.e6, holdlow = 1.e6, holdhigh = -1.e6, overlap = 0., holdover = 0., first_below = -1.;
    double path = 0., peak = 0., peak_q = 0., time_on_load = 0., max_speed = 0.;
    Vec before{};
    double unwrapped = 0.;
    double raw_max[4]{}, limited[4]{};
    static void update(double *m, const Vec &a) {
        double v[] = {std::abs(a[2]), std::hypot(a[0], a[1]), std::hypot(a[3], a[4]), std::abs(a[5])};
        for (int i = 0; i < 4; i++)
            m[i] = std::max(m[i], v[i]);
    }
    template <class Driver>
    void observe(const Vec &truth, const Vec &raw, const Driver &ctl, double pen, int points, int invalid,
                 double now, double dt, double yaw0) {
        const double depth = -truth[2];
        if (now > dt * 1.5) {
            const double delta = std::remainder(truth[5] - before[5], 360. * rad);
            path += std::abs(delta) / rad;
            unwrapped += delta;
            max_speed = std::max(max_speed, std::abs(delta) / (rad * dt));
        }
        before = truth;
        (void)yaw0;
        peak_q = std::max(peak_q, std::abs(unwrapped) / rad);
        contact_ticks += points > 0;
        contacts += points;
        unexpected += invalid;
        overlap = std::max(overlap, pen);
        maxz = std::max(maxz, depth);
        if (depth >= 1.5 && first_below < 0.)
            first_below = now;
        if (ctl.hold()) {
            holdlow = std::min(holdlow, depth);
            holdhigh = std::max(holdhigh, depth);
            holdover = std::max(holdover, pen);
            hold_count++;
        }
        update(raw_max, raw);
        update(limited, ctl.guard());
        update(limited, ctl.f());
        if (connector::Monitor::overload(raw))
            raw_samples++;
        if (ctl.f()[2] > .05)
            time_on_load += dt;
        geometry.observe(truth.data(), ctl.hold());
        const double bound = 18.822 * std::hypot(std::sin(truth[3]), std::sin(truth[4]));
        if (depth - .762 + bound > 0)
            early.observe(truth.data());
        if (depth - .762 - bound > .02) {
            partial.observe(truth.data());
            partial_frames++;
        }
    }
    template <class Output> void write(Output &s) {
        s << ',' << first_below << ',' << maxz << ',' << overlap << ',' << holdover << ',' << hold_count
          << ',' << (hold_count ? holdlow : 0.) << ',' << (hold_count ? holdhigh : 0.);
        for (double v : raw_max)
            s << ',' << v;
        for (double v : limited)
            s << ',' << v;
        s << ',' << contact_ticks << ',' << contacts << ',' << unexpected;
        geometry.write(s);
        s << ',' << path << ',' << peak_q << ',' << raw_samples << ',' << time_on_load << ',' << max_speed
          << ',' << partial_frames;
        for (auto v : {partial, early})
            s << ',' << v.slot << ',' << v.pilot << ',' << v.key_floor;
    }
};
inline constexpr char columns[] =
    "id,policy,reason,ticks,elapsed_s,wall_s,first_touch_s,scan_start_s,detected_s,tests,transitions,"
    "retries,swept_deg,max_twist_deg,end_x,end_y,end_depth,end_tx,end_ty,end_yaw,first_1p5_s,max_depth,"
    "max_overlap_mm,hold_overlap_mm,hold_count,hold_min,hold_max,peak_fz,peak_xy,peak_bend,peak_twist,"
    "filtered_fz,filtered_xy,filtered_bend,filtered_twist,contact_ticks,contacts,unexpected,check_frames,"
    "hold_min_slot,hold_min_pilot,hold_min_floor,hold_min_tip,engaged_frames,engaged_min_slot,engaged_"
    "min_pilot,engaged_min_floor,engaged_min_tip,actual_yaw_path,actual_max_yaw,raw_exceeds,loaded_s,max_"
    "yaw_speed,partial_frames,partial_slot,partial_pilot,partial_floor,early_slot,early_pilot,early_"
    "floor";
} // namespace research
