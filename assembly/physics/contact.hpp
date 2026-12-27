#pragma once
#include "device.hpp"
#include "coupling.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
#include <cstdio>
#include <algorithm>
#include <cstring>
namespace held {
using namespace research;
using namespace study;
using std::abs;
using std::max;
using std::min;
struct Topology {
    int wrist, tool, shell, table, ring, tip[224]{}, band = -1;
    double dt;
    int hz;
    explicit Topology(const mjModel *m) {
        auto id = [&](const char *s) { return mj_name2id(m, mjOBJ_BODY, s); };
        wrist = id("frozen_hand");
        tool = id("instrumented_tool");
        shell = id("socket");
        table = id("plate");
        ring = id("ring");
        if (m->ngeom >= 224 || min({wrist, tool, shell, table}) < 1 || m->nu != 11 || m->nv < 21 ||
            m->nv > 23 || m->neq != 4 || m->nsensordata != 6)
            throw std::runtime_error("rig model mismatch");
        dt = m->opt.timestep;
        hz = int(std::lround(1. / dt));
        if (abs(dt * hz - 1) > 1e-8 || hz % 240 != 0)
            throw std::runtime_error("timing configuration");
        band = mj_name2id(m, mjOBJ_GEOM, "seat");
        for (int i = 0; i < m->ngeom; i++) {
            const char *g = mj_id2name(m, mjOBJ_GEOM, i);
            tip[i] = (g && g[0] == 'f' && g[1] >= '1' && g[1] <= '3') ? g[1] - '1' : -1;
        }
    }
};
struct Contact {
    V3 digits{}, f{}, moment{};
    double table = 0., pad_depth = 0., normal = 0., distance = 0., other = 0., single = 0.;
    int socket = 0, unexpected = 0;
    Contact(const mjModel *m, const mjData *d, const Topology &b) {
        for (int i = 0; i < d->ncon; i++) {
            auto &c = d->contact[i];
            const int p = c.geom[0], q = c.geom[1];
            if (p < 0 || q < 0) {
                unexpected++;
                continue;
            }
            const int u = m->geom_bodyid[p], v = m->geom_bodyid[q];
            if((u==b.tool&&v==b.ring)||(v==b.tool&&u==b.ring))continue;
            double w[6];
            mj_contactForce(m, d, i, w);
            if (b.tip[p] >= 0 || b.tip[q] >= 0) {
                const int finger = b.tip[p] >= 0 ? b.tip[p] : b.tip[q], h = b.tip[p] >= 0 ? q : p;
                digits[finger] += .001 * w[0];
                if (h != b.band)
                    other += .001 * w[0];
                if (w[0] > 0.)
                    pad_depth = max(pad_depth, -1000. * c.dist);
            } else if (u == b.table || v == b.table)
                table += .001 * w[0];
            else if ((u == b.tool && v == b.shell) || (v == b.tool && u == b.shell)) {
                socket++;
                normal += w[0] * .001;
                single = max(single, w[0] * .001);
                distance = max(distance, -c.dist);
                const double factor = v == b.tool ? .001 : -.001;
                R3 R{};
                std::copy_n(c.frame, 9, R.data());
                R = transpose(R);
                V3 force = scale(factor, map3(R, v3(w))), spin = scale(factor, map3(R, v3(w + 3)));
                f = plus(f, force);
                V3 arm = minus(v3(c.pos), v3(d->xpos + 3 * b.tool));
                moment = plus(moment, plus(spin, cross(arm, force)));
            } else
                unexpected++;
        }
    }
    Vec local(const Pose &frame) const {
        auto S = transpose(frame.r);
        auto force = map3(S, f), mt = map3(S, moment);
        return {force[0], force[1], force[2], mt[0], mt[1], mt[2]};
    }
};
struct Tether {
    // value [0..2] world force (N), [3] torsional stiffness N mm/rad,
    // [4] viscosity, [5] start time, [6] ramp, [7] free offset in rad,
    // [8] accumulated spin, [9] maximum excursion, [10] line torque,
    // [11..19] previous orientation, [20] variation, [21] valid.
    double *y;
    explicit Tether(double *state) : y(state) {}
    void apply(const mjModel *m, mjData *d, const Topology &b, const Pose &h) {
        double path = 0.;
        if (y[21] > 0.) {
            R3 last;
            std::copy_n(y + 11, 9, last.begin());
            V3 step = rotation_error(h.r, last, 1.);
            const auto forw = map3(transpose(h.r), step);
            path = forw[2];
        }
        std::copy_n(h.r.begin(), 9, y + 11);
        y[21] = 1.;
        y[8] += path;
        y[9] = max(y[9], abs(y[8]));
        y[20] += abs(path);
        double u = std::clamp((d->time - y[5]) / max(.02, y[6]), 0., 1.);
        y[10] = u * (-y[3] * (y[8] - y[7]) - y[4] * path / b.dt);
        V3 lever = map3(h.r, minus(V3{0., 0., 31.0134}, v3(m->body_ipos + 3 * b.tool)));
        V3 f = scale(1000. * u, v3(y));
        V3 moment = plus(cross(lever, f), map3(h.r, {0., 0., 1000. * y[10]}));
        auto forces = d->xfrc_applied + 6 * b.tool;
        std::copy_n(f.begin(), 3, forces);
        std::copy_n(moment.begin(), 3, forces + 3);
    }
};
inline double min3(const V3 &v) { return min({v[0], v[1], v[2]}); }
inline double max3(const V3 &v) { return max({v[0], v[1], v[2]}); }
struct Scores {
    double pad = 0., grasp = 0., offregion = 0., arm = 0., palm = 0., finger = 0., height = 0., slide = 0.,
           rod = 0.;
    double gap_s = 0., longest = 0., missing = 0., floor = 0., peak_wrist = 0., velocity = 0.;
    double final_fz = 0., final_xy = 0., final_z2 = 0., seat = 0., start_w = 0., mass = 0., w0 = 0.;
    int warnings = 0, bad = 0, actuator = 0, unexpected = 0, ontable = 0, tail = 0, steps = 0;
    V3 normals{}, last{};
    void add(const mjModel *m, const mjData *d, const Topology &b, const Contact &c, bool loaded,
             bool last_window) {
        steps++;
        pad = max(pad, c.pad_depth);
        grasp = max(grasp, max3(c.digits));
        offregion = max(offregion, c.other);
        if (c.other > .02)
            bad++;
        unexpected += c.unexpected;
        seat = max(seat, c.normal);
        const double vertical = -.001 * d->sensordata[2];
        const double lateral = .001 * std::hypot(d->sensordata[0], d->sensordata[1]);
        peak_wrist = max(peak_wrist, .001 * mju_norm3(d->sensordata));
        if (steps == 1)
            start_w = vertical;
        for (int j = 0; j < 3; j++)
            rod = max(rod, 1000. * abs(d->ten_length[j] - 68.));
        for (int j = 0; j < m->nu; j++) {
            double z = abs(d->actuator_force[j]);
            auto &x = (j < 7) ? arm : (j == 7 ? palm : finger);
            x = max(x, z * 1.e-6);
            if (z >= m->actuator_forcerange[2 * j + 1] - .001)
                actuator++;
            if (j < 7)
                velocity = max(velocity, abs(d->qvel[j]));
        }
        if (loaded) {
            gap_s = min3(c.digits) < .5 ? gap_s + b.dt : 0.;
            if (gap_s > 0.)
                missing += b.dt;
            longest = max(longest, gap_s);
            floor = max(floor, c.table);
            if (c.table > .02)
                ontable++;
        }
        if (last_window) {
            final_fz += vertical;
            final_xy += lateral;
            final_z2 += vertical * vertical;
            for (int j = 0; j < 3; j++)
                normals[j] += c.digits[j];
            tail++;
        }
        if (b.ring >= 0)
            slide = max(slide, abs(d->qpos[22]));
        last = c.digits;
        for (int i = 0; i < mjNWARNING; i++)
            warnings = max(warnings, d->warning[i].number);
    }
    int write(double *a) const {
        double tail_count = max(1, tail);
        double mu = final_fz / tail_count;
        double sigma = std::sqrt(max(0., final_z2 / tail_count - mu * mu));
        int i = 0;
        for (double v : {pad, grasp, offregion, arm, palm, finger, velocity, rod, longest, missing, floor,
                         peak_wrist, start_w, mu, sigma, final_xy / tail_count, seat, slide})
            a[i++] = v;
        for (auto p : {warnings, bad, actuator, unexpected, ontable, tail, steps})
            a[i++] = p;
        for (double x : normals)
            a[i++] = x / tail_count;
        for (double x : last)
            a[i++] = x;
        return i;
    }
};
} // namespace held
