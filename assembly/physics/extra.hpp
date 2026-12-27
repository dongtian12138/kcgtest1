// Retrospective only. Reconstruct conservative separations from the omitted
// mesh pairs. Arguments are from the SAME instant. Never generate a command.
#pragma once
#include "contact.hpp"
namespace held {
struct Space {
    std::array<double, 7> least;
    double peak = -1.e6, at = -1., slide = 0., slope = 0., ecc = 0.;
    int n = 0, unresolved = 0;
    double alternative = 1.e6, front = 1.e6;
    int uncertain = 0, exterior = 0;
    Space() { least.fill(1.e6); }
    void add(const Pose &M, double h, double dt) {
        const double c = M.r[8], s = std::hypot(M.r[2], M.r[5]);
        const double d = -M.p[2], e = std::hypot(M.p[0], M.p[1]), k = std::sqrt(3.);
        if (std::abs(c * c + s * s - 1.) > 1.e-8)
            throw std::runtime_error("invalid axes");
        // At either axial extreme a nonpositive slack is inconclusive.
        const double v[] = {min(c - k * s, 1.54 - h),
                            10. - d + (1.54 - h) * c - 23.68 * s,
                            21.05 * c - s * (6.3 - h) - e - 20.54,
                            (c - k * s) * 31.73 + (k * k - 1.) * s * 6.30 - (k * c - s) * h - e - 19.58 -
                                k * d,
                            (9. - h) * c - 23.68 * s - d,
                            7.64 * c - 18.23 * s - d,
                            9.46 * c - 14.48 * s - d};
        bool ok = true;
        for (int j = 0; j < 7; j++) {
            if (!std::isfinite(v[j]))
                throw std::runtime_error("invalid slack");
            least[j] = min(least[j], v[j]);
            if (v[j] <= 0.)
                ok = false;
        }
        if (!ok)
            ++unresolved;
        const double gap = (1.54 - h) * c - 23.68 * s - d;
        const double best = max(v[2], gap);
        alternative = min(alternative, best);
        if (v[2] <= 0.) {
            ++exterior;
            front = min(front, gap);
        }
        for (int j = 0; j < 7; j++)
            if ((j == 2 ? best : v[j]) <= 0.) {
                ++uncertain;
                break;
            }
        if (d > peak) {
            peak = d;
            at = dt * n;
            slide = h;
            slope = s;
            ecc = e;
        }
        ++n;
    }
    template <class S> static void columns(S &stream) {
        for (auto k : {"valid", "range", "lip", "thread", "back", "band", "pin", "peak", "t", "h", "s", "e",
                       "steps", "unknown"})
            stream << ",space_" << k;
        stream << ",alternative_min,front_min,lip_fail,still_open";
    }
    template <class S> void write(S &stream) const {
        for (double x : least)
            stream << ',' << x;
        stream << ',' << peak << ',' << at << ',' << slide << ',' << slope << ',' << ecc << ',' << n << ','
               << unresolved;
        stream << ',' << alternative << ',' << front << ',' << exterior << ',' << uncertain;
    }
};
} // namespace held
