// Simulation-only. All distances in mm, angles in radians, forces in N,
// moments in N mm, time in seconds. +Z points out of the socket.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include "tuning.hpp"
#include <cstdint>
namespace connector {
using Six = std::array<double, 6>;
constexpr double deg = 3.14159265358979323846 / 180.;
inline double clip(double v, double a) { return std::clamp(v, -a, a); }
inline double norm(const Six &v, int i) { return std::hypot(v[i], v[i + 1]); }
inline void limit(Six &v, int i, double max_norm) {
    const double n = norm(v, i);
    if (n > max_norm) {
        v[i] *= max_norm / n;
        v[i + 1] *= max_norm / n;
    }
}
// The caller verifies calibration, sensor validity and frame transformations.
// Report the age of the oldest component of the pair, including resampling delay.
// Tick is the servo tick. Reusing the same F/T sample is allowed only within age.
struct Sample {
    Six position, wrench;
    double age;
    std::int64_t tick;
    bool valid;
};
inline bool exceeds(double x,double level){return level>0. && x>level;}
struct Monitor {
    Tuning bounds;
    bool high(const Six& v)const{
        return exceeds(std::abs(v[2]),bounds.threshold_axial) || exceeds(norm(v,0),bounds.threshold_side) ||
            exceeds(norm(v,3),bounds.threshold_bending) || exceeds(std::abs(v[5]),bounds.threshold_twist);
    }
    Six guard{}, filtered{}, mean{}, bias{}, rapid{};
    double t = 0., dt, travel;
    int count = 0;
    // This port supplies already-compensated 0.05 N axial bins.
    static constexpr double bin = .05;
    std::int64_t tare_units = 0, axial_units = 0;
    std::int64_t tick = -1;
    bool ready = false, fast;
    // Estimate fluctuations of the quantity actually tested. Consecutive
    // windows can overlap. This describes the baseline, not a confidence bound.
    std::array<double,240> tare_window{};
    double baseline_mean=0.,baseline_m2=0.,baseline_sum=0.,noise_z=0.;
    // Torque change is measured on the same two filters later used during rotation.
    // The samples are correlated, so this is a scale estimate only.
    double avg_delta=0.,sum_delta=0.,noise_delta=0.;
    int n_delta=0;
    void see_tare(double z){
        const int n=int(bounds.average_ticks);
        auto &old=tare_window[(count-1)%n];
        baseline_sum+=z-old;old=z;
        if(count<n)return;
        double m=baseline_sum/n,d=m-baseline_mean;
        baseline_mean+=d/(count-n+1);
        baseline_m2+=d*(m-baseline_mean);
        if(count>n)noise_z=std::sqrt(std::max(0.,baseline_m2/(count-n)));
    }
    double tolerance(double normal) const{
        return normal>0.? std::max(normal,noise_z*bounds.baseline_factor):0.;
    }
    double axial()const{return bounds.baseline_factor>0.?mean[2]:filtered[2];}
    static bool overload(const Six &f) {
        return std::abs(f[2]) > .75 || norm(f, 0) > .30 || norm(f, 3) > 20. || std::abs(f[5]) > 15.;
    }
    bool outside(const Six &q) const {
        return std::abs(q[2]) > 12. || norm(q, 0) > 2. || norm(q, 3) > deg || std::abs(q[5]-bounds.axis_shift_deg*deg) > travel;
    }
    Monitor(double period, double available_rad, bool quick)
        : dt(period), travel(available_rad), fast(quick) {}
    const char *check(const Sample &o, const Six &cmd) {
        const auto &q = o.position;
        if (!o.valid)
            return "INVALID";
        if (o.tick < 0 || (tick >= 0 && o.tick - 1 != tick))
            return "CLOCK";
        tick = o.tick;
        for (int i = 0; i < 6; i++)
            if (!std::isfinite(q[i]) || !std::isfinite(o.wrench[i]))
                return "INVALID";
        if (!std::isfinite(o.age) || o.age < 0. || o.age > .050)
            return "STALE";
        if (outside(q))
            return "TRAVEL";
        if (std::abs(cmd[2] - q[2]) > .65 || std::hypot(cmd[0] - q[0], cmd[1] - q[1]) > .65 ||
            std::abs(cmd[5] - q[5]) > .65 * deg || std::hypot(cmd[3] - q[3], cmd[4] - q[4]) > .55 * deg)
            return "TRACKING";
        // The known stand-off must guarantee the first 3.4 s are unloaded.
        // Never subtract the estimated constant bias from the original guard.
        // Validate the declared packet format before converting to integer.
        const double units = o.wrench[2] / bin;
        if (std::abs(units) > 1.e6 || std::abs(units - std::round(units)) > 1.e-7)
            return "INVALID";
        axial_units = std::llround(units);
        if (t > .4 && t < 3.4) {
            ++count;
            see_tare(o.wrench[2]);
            tare_units += axial_units;
            for (int i = 0; i < 6; i++)
                bias[i] += (o.wrench[i] - bias[i]) / count;
        }
        if (!ready && t >= 3.4) {
            if (count < 50 || exceeds(norm(bias,0),bounds.tare_max_xy) || exceeds(std::abs(bias[2]),tolerance(bounds.tare_max_z)) || exceeds(norm(bias, 3),bounds.drift_moment) ||
                exceeds(std::abs(bias[5]),bounds.drift_twist))
                return "BIAS";
            for (int i = 0; i < 6; i++) {
                filtered[i] -= bias[i];
                mean[i] -= bias[i];
            }
            ready = true;
        }
        for (int i = 0; i < 6; i++) {
            const double value = o.wrench[i] - (ready ? bias[i] : 0.);
            guard[i] += dt / (.05 + dt) * (o.wrench[i] - guard[i]);
            rapid[i] += dt / (.008 + dt) * (o.wrench[i] - rapid[i]);
            filtered[i] += dt / (.05 + dt) * (value - filtered[i]);
            mean[i] += dt / (bounds.sense_time + dt) * (value - mean[i]);
        }
        if(t>.4 && t<3.4) {
            const double v=filtered[5]-mean[5],a=v-avg_delta;
            avg_delta+=a/++n_delta;
            sum_delta+=a*(v-avg_delta);
            if(n_delta>1)noise_delta=std::sqrt(sum_delta/(n_delta-1));
        }
        t += dt;
        if (high(guard) || high(filtered))
            return "LOAD";
        if (fast && high(rapid))
            return "BURST";
        if (!ready && t > .20 && (exceeds(std::abs(guard[2]),bounds.preload_z) || exceeds(norm(guard,0),bounds.preload_xy)))
            return "PRELOAD";
        return nullptr;
    }
};
} // namespace connector
