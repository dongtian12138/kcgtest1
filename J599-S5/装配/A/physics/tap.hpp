// Read-only diagnostic. No physics or contact values enter the search object.
// The calling program checks fixed record width and matches controller inputs.
#pragma once
#include <fstream>
namespace held {
struct Tap {
    int keys[5]{};
    std::ofstream out;
    int rate = 0;
    Tap(const mjModel *m, const char *log, int sample) : rate(sample) {
        if (!rate)
            return;
        for (int i = 0; i < 5; ++i) {
            const std::string name = "key" + std::to_string(i);
            keys[i] = mj_name2id(m, mjOBJ_GEOM, name.c_str());
            if (keys[i] < 0)
                throw std::runtime_error("key log");
        }
        if (!log || !log[0])
            throw std::runtime_error("missing signal log");
        out.exceptions(std::ios_base::failbit | std::ios_base::badbit);
        out.open(std::string(log) + ".feel", std::ios::binary | std::ios::trunc);
    }
    void add(int n, const mjModel *m, const mjData *d, const Topology &b, const Vec &raw,
             const Sensor &sensor, const Engine &ctl, const Vec &loads, const Contact &c, const Vec &truth,
             const Vec &rel, const double *wire, const Obstacle &block) {
        if (!rate || (rate == 1 && n % ctl.stride))
            return;
        double normal[5]{};
        for (int i = 0; i < d->ncon; ++i) {
            const auto &z = d->contact[i];
            for (int j = 0; j < 5; ++j)
                if ((z.geom[0] == keys[j] && m->geom_bodyid[z.geom[1]] == b.shell) ||
                    (z.geom[1] == keys[j] && m->geom_bodyid[z.geom[0]] == b.shell)) {
                    double v[6];
                    mj_contactForce(m, d, i, v);
                    normal[j] += v[0] * .001;
                }
        }
        const auto &x = ctl.instance;
        // All positions/angles in mm/rad, all wrenches in N and N mm.
        double a[100]{};
        int k = 0;
        a[k++] = n;
        a[k++] = int(x.mode);
        for (int i = 0; i < 6; ++i)
            a[k++] = .001 * d->sensordata[i];
        for (auto v : {raw, sensor.measured, x.obs.filtered, sensor.q, x.cmd, truth, loads, rel})
            for (double u : v)
                a[k++] = u;
        for (double u : normal)
            a[k++] = u;
        for (double u : {c.normal, c.distance, wire[8], wire[10], block.last, x.spin, x.plateau, x.loaded,
                         x.release_value, x.fall_at, x.stroke_at, double(x.stroke_bins), x.tare_z, x.declared,
                         x.first, x.begin, x.detected})
            a[k++] = u;
        if (k != 78)
            throw std::runtime_error("diagnostic schema");
        out.write(reinterpret_cast<const char *>(a), sizeof(double) * k);
    }
};
} // namespace held
