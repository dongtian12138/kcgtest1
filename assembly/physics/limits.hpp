// Diagnostic controller variants. Limits apply to the estimated tool in
// the initial estimated axes. They do not bind passive motion on the plant.
#pragma once
#include <cmath>
#include <algorithm>
namespace research {
struct Bounds {
    bool enabled = false;
    double xy=.12, tilt=.00165, axial=.24, yaw=.44;
    int hits = 0;
    Vec before{}, after{};
    std::array<double, 4> peak{}, peak_final{};
    static std::array<double, 4> rates(const Vec &z) {
        return {std::hypot(z[0], z[1]), std::abs(z[2]), std::hypot(z[3], z[4]), std::abs(z[5]) / rad};
    }
    void apply(V3 &v, V3 &w, const R3 &home) {
        auto axes = transpose(home);
        auto a = map3(axes, v), b = map3(axes, w);
        before = {a[0], a[1], a[2], b[0], b[1], b[2]};
        after = before;
        auto q = rates(before);
        if (enabled) {
            if(xy>0.)connector::limit(after,0,xy);
            if(tilt>0.)connector::limit(after,3,tilt);
            if(axial>0.)after[2]=connector::clip(after[2],axial);
            if(yaw>0.)after[5]=connector::clip(after[5],yaw*rad);
            if (before != after) {
                ++hits;
                v = map3(home, v3(after.data()));
                w = map3(home, v3(after.data() + 3));
            }
        }
        auto t = rates(after);
        for (int j = 0; j < 4; j++) {
            peak[j] = std::max(peak[j], q[j]);
            peak_final[j] = std::max(peak_final[j], t[j]);
        }
    }
    template <class Output> static void columns(Output &o) {
        o << ",limit_hits";
        for (auto label : {"combined", "clamped"})
            for (auto field : {"xy", "z", "tilt", "yaw"})
                o << ',' << label << '_' << field;
    }
    template <class Output> void write(Output &o) const {
        o << ',' << hits;
        for (auto &set : {peak, peak_final})
            for (double v : set)
                o << ',' << v;
    }
};
} // namespace research
