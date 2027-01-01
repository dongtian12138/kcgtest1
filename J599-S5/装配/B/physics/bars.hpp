#pragma once
#include <string>
#include <vector>
namespace held {
struct Bars {
    std::vector<int> kind;
    int points = 0, other = 0, bits = 0;
    double first = -1., last = -1., peak = 0.;
    explicit Bars(const mjModel *m) : kind(m->ngeom, 0) {
        for (int i = 0; i < m->ngeom; ++i) {
            const char *p = mj_id2name(m, mjOBJ_GEOM, i);
            if (!p)
                continue;
            std::string s(p);
            if (s.find("wallstop") == 0)
                kind.at(i) = 1;
            if (s.find("key") == 0)
                kind.at(i) = 2 + std::stoi(s.substr(3));
        }
    }
    void add(const mjModel *m, const mjData *d, double t) {
        for (int j = 0; j < d->ncon; ++j) {
            const int *ids = d->contact[j].geom;
            int a = kind.at(ids[0]), b = kind.at(ids[1]);
            if (a != 1 && b != 1)
                continue;
            ++points;
            if (first < 0.)
                first = t;
            last = t;
            if (a == 1)
                a = b;
            if (a < 2)
                ++other;
            else
                bits |= 1 << (a - 2);
            double f[6]{};
            mj_contactForce(m, d, j, f);
            peak = std::max(peak, .001 * f[0]);
        }
    }
    template <class T> static void columns(T &r) {
        r << ",bar_contacts,bar_outside,bar_mask,bar_first,bar_last,bar_peak";
    }
    template <class T> void write(T &r) const {
        r << ',' << points << ',' << other << ',' << bits << ',' << first << ',' << last << ',' << peak;
    }
};
} // namespace held
