// Offline evaluator. Raw state and contact information never enter the search policy.
#pragma once
#include "geometry_data.hpp"
#include <cmath>
#include <algorithm>
#include <array>
namespace geometry {
struct Bounds {
    double pilot = 1e3, slot = 1e3, key_floor = 1e3, tip = 1e3;
    int frames = 0;
    template <class Scalar> void observe(const Scalar *q) {
        ++frames;
        const double x = q[0], y = q[1], z = q[2], sx = std::sin(q[3]), cx = std::cos(q[3]),
                     sy = std::sin(q[4]), cy = std::cos(q[4]), sz = std::sin(q[5]), cz = std::cos(q[5]);
        double r[3][3] = {{cy * cz, -cy * sz, sy},
                          {cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy},
                          {sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy}};
        // Conservative cylinder envelope, restricted to the straight section.
        double a = (std::max(0., -z - .381)) / std::max(.01, r[2][2]);
        double ex = x + a * r[0][2], ey = y + a * r[1][2];
        double rr = std::sqrt(std::max(x * x + y * y, ex * ex + ey * ey));
        pilot = std::min(pilot, 17.9705 - rr - 17.83715 / std::max(.01, r[2][2]));
        for (const auto &key : keys) {
            double p[16][3], depth = 1e3;
            auto check = [&](double xx, double yy, double zz) {
                for (const auto &pl : key.plane)
                    slot = std::min(slot, xx * pl[0] + yy * pl[1] + zz * pl[2] - pl[3]);
                key_floor = std::min(key_floor, 19.0373 - std::sqrt(xx * xx + yy * yy));
            };
            bool inside = false, outside = false;
            for (int i = 0; i < key.nv; i++) {
                const auto *v = key.v[i];
                auto *t = p[i];
                for (int k = 0; k < 3; k++)
                    t[k] = q[k] + r[k][0] * v[0] + r[k][1] * v[1] + r[k][2] * v[2];
                if (v[2] < .763)
                    depth = std::min(depth, -t[2]);
                if (t[2] < 0.) {
                    inside = true;
                    check(t[0], t[1], t[2]);
                } else
                    outside = true;
            }
            tip = std::min(tip, depth);
            if (inside && outside) {
                for (int j = 0; j < key.ne; j++) {
                    const auto *u = p[key.edge[j][0]], *v = p[key.edge[j][1]];
                    if ((u[2] < 0.) != (v[2] < 0.)) {
                        double f = u[2] / (u[2] - v[2]);
                        check(u[0] + f * (v[0] - u[0]), u[1] + f * (v[1] - u[1]), 0.);
                    }
                }
            }
        }
    }
};
struct Evaluation {
    Bounds hold, engaged;
    template <class Scalar> void observe(const Scalar *q, bool holding) {
        if (holding)
            hold.observe(q);
        if (-q[2] - .7621 - 18.822 * std::hypot(std::sin(q[3]), std::sin(q[4])) > .15)
            engaged.observe(q);
    }
    template <class Stream> void write(Stream &s) {
        for (auto b : {hold, engaged})
            s << ',' << b.frames << ',' << (b.frames ? b.slot : 0.) << ',' << (b.frames ? b.pilot : 0.) << ','
              << (b.frames ? b.key_floor : 0.) << ',' << (b.frames ? b.tip : 0.);
    }
};
} // namespace geometry
