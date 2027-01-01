// Offline MuJoCo 3.3.7 experiments in a single, isolated OS process.
// Never generate contacts. A conclusive lower bound may skip an empty pair.
// Changing a model or the collision implementation requires validation anew.
#pragma once
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
namespace clearance {
using V = std::array<double, 3>;
using R = std::array<double, 9>;
inline double dot(const V &a, const V &b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(const V &a) { return std::sqrt(dot(a, a)); }
inline V sub(const V &a, const V &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V cross(const V &a, const V &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline V transpose(const double *a, const V &v) {
    return {a[0] * v[0] + a[3] * v[1] + a[6] * v[2], a[1] * v[0] + a[4] * v[1] + a[7] * v[2],
            a[2] * v[0] + a[5] * v[1] + a[8] * v[2]};
}
struct Plane {
    V n;
    double h;
};
struct Mesh {
    double radius = 0.;
    std::vector<V> p;
    std::vector<Plane> faces;
    bool finite = true;
    double upper(const V &v) const {
        double x = -std::numeric_limits<double>::infinity();
        for (const V &a : p)
            x = std::max(x, dot(a, v));
        return x;
    }
    void build(const mjModel *m, int g) {
        if (m->geom_type[g] != mjGEOM_MESH)
            return;
        const int id = m->geom_dataid[g], nv = m->mesh_vertnum[id];
        if (nv < 4 || nv > 2048)
            return;
        for (int j = 0; j < nv; j++) {
            auto f = m->mesh_vert + 3 * (m->mesh_vertadr[id] + j);
            p.push_back({f[0], f[1], f[2]});
            double r = norm(p.back());
            if (!std::isfinite(r) || r > 100.)
                finite = false;
            radius = std::max(radius, r);
        }
        // Large meshes are used as support sets only. A coarse subset of
        // directions suffices: failure to find a separator falls through.
        if (!finite || nv > 96)
            return;
        for (int j = 0; j < m->mesh_facenum[id] && faces.size() < 44; j++) {
            const int *f = m->mesh_face + 3 * (m->mesh_faceadr[id] + j);
            for (int k = 0; k < 3; k++)
                if (f[k] < 0 || f[k] >= nv)
                    throw std::runtime_error("face index");
            auto n = cross(sub(p[f[1]], p[f[0]]), sub(p[f[2]], p[f[0]]));
            const double len = norm(n);
            if (len < 1.e-11)
                continue;
            for (auto &y : n)
                y /= len;
            if (std::any_of(faces.begin(), faces.end(),
                            [&](const Plane &z) { return dot(n, z.n) > .9999999; }))
                continue;
            faces.push_back({n, upper(n)});
        }
    }
};
struct Relative {
    V t;
    R r;
    Relative() = default;
    Relative(const mjData *d, int a, int b) {
        const auto A = d->geom_xmat + 9 * a, B = d->geom_xmat + 9 * b;
        auto x = d->geom_xpos + 3 * a, y = d->geom_xpos + 3 * b;
        t = transpose(A, {y[0] - x[0], y[1] - x[1], y[2] - x[2]});
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                r[3 * i + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
    }
    double drift(const Relative &w, double radius) const {
        double rr = 0.;
        for (int j = 0; j < 9; j++) {
            double f = r[j] - w.r[j];
            rr += f * f;
        }
        return norm(sub(t, w.t)) + std::sqrt(rr) * radius;
    }
    double test(const Plane &h, const Mesh &b) const {
        auto v = transpose(r.data(), h.n);
        for (auto &x : v)
            x = -x;
        return dot(t, h.n) - h.h - b.upper(v);
    }
};
struct Memo {
    Relative frame{};
    double slack = 0.;
    int axis = 0, rest = 0;
};
struct Counts {
    std::uint64_t calls = 0, skip = 0, reuse = 0, certify = 0, attempts = 0, contacts = 0, mistakes = 0,
                  samples = 0;
    double smallest = 1.e5, smallest_check = 1.e5;
    void print(std::ostream &s) const {
        s << calls << ',' << skip << ',' << reuse << ',' << certify << ',' << attempts << ',' << contacts
          << ',' << mistakes << ',' << samples << ',' << smallest << ',' << smallest_check;
    }
};
class Guard {
    const mjModel *m;
    std::vector<Mesh> meshes;
    std::unordered_map<std::size_t,Memo> history;
    mjfCollision original;
    bool shadow;
    // The geometric test is a sufficient condition only. In particular a
    // result close to the numerical tolerance goes to the original collider.
    const double floor;
    static inline Guard *installed = nullptr;
    static int callback(const mjModel *m, const mjData *d, mjContact *c, int a, int b, mjtNum margin) {
        auto &g = *installed;
        if (m != g.m || margin != 0. || !std::isfinite(d->time))
            return g.original(m, d, c, a, b, margin);
        return g.query(d, c, a, b, margin);
    }
    bool separate(const mjData *d, int a, int b, Counts &stats) {
        if (meshes[a].p.size() > meshes[b].p.size())
            std::swap(a, b);
        auto &memo = history[std::size_t(a)*m->ngeom+b];
        if (memo.rest > 0) {
            --memo.rest;
            return false;
        }
        const Mesh &x = meshes[a];
        const Mesh &y = meshes[b];
        if (x.faces.empty() || y.p.empty() || !x.finite || !y.finite)
            return false;
        const Relative w(d, a, b);
        auto bound = memo.slack > floor ? memo.slack - w.drift(memo.frame, y.radius) : 0.;
        if (bound > floor) {
            ++stats.reuse;
        } else {
            ++stats.attempts;
            int best = memo.axis;
            bound = 0.;
            for (size_t i = 0; i < x.faces.size(); i++) {
                int j = (i + memo.axis) % x.faces.size();
                auto score = w.test(x.faces[j], y);
                if (score > bound) {
                    best = j;
                    bound = score;
                }
                if (bound > .015)
                    break;
            }
            // A failed proof stays an ordinary collision request. In the
            // next few calls skip only our extra work, never MuJoCo's test.
            if (!(bound > floor)) {
                memo.slack = 0.;
                memo.rest = 24;
                return false;
            }
            memo.frame = w;
            memo.slack = bound;
            memo.axis = best;
            ++stats.certify;
        }
        if (shadow && stats.skip % 1021 == 0) {
            // Independent world-frame projections, every 1021st proof.
            V normal{};
            mju_mulMatVec3(normal.data(), d->geom_xmat + 9 * a, x.faces[memo.axis].n.data());
            auto support = [&](int g, const Mesh &points, double sign) {
                double high = -1.e20;
                for (auto &u : points.p) {
                    V v;
                    mju_mulMatVec3(v.data(), d->geom_xmat + 9 * g, u.data());
                    mju_addTo3(v.data(), d->geom_xpos + 3 * g);
                    high = std::max(high, sign * dot(normal, v));
                }
                return high;
            };
            double gap = -support(b, y, -1.) - support(a, x, 1.);
            stats.smallest_check = std::min(stats.smallest_check, gap);
            ++stats.samples;
            if (!(gap >= bound - 1.e-9 && gap > 0.))
                ++stats.mistakes;
        }
        stats.smallest = std::min(stats.smallest, bound);
        return true;
    }
    int query(const mjData *d, mjContact *c, int a, int b, mjtNum margin) {
        int idx =
            (m->geom_contype[a] == 1 || m->geom_contype[b] == 1) ? (a == pilot || b == pilot ? 0 : 1) : 2;
        Counts &stats = tally[idx];
        ++stats.calls;
        const bool avoid = separate(d, a, b, stats);
        if (avoid) {
            ++stats.skip;
            if (!shadow)
                return 0;
        }
        int n = original(m, d, c, a, b, margin);
        stats.contacts += n;
        if (n && avoid)
            ++stats.mistakes;
        return n;
    }

  public:
    int pilot;
    Counts tally[3];
    Guard(const Guard &) = delete;
    Guard &operator=(const Guard &) = delete;
    explicit Guard(const mjModel *model, bool dry)
        : m(model), meshes(model->ngeom), history(),
          original(mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH]), shadow(dry),
          floor(std::max(.00020, 100. * model->opt.ccd_tolerance)) {
        if (!original || installed || model->ngeom != 1945 || model->nmesh != 1944 || mj_version() != 337)
            throw std::runtime_error("unsupported collider");
        pilot = mj_name2id(m, mjOBJ_GEOM, "pilot");
        if (pilot < 0)
            throw std::runtime_error("wrong fixture");
        for (int i = 0; i < m->ngeom; i++)
            meshes[i].build(m, i);
        installed = this;
        mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH] = callback;
    }
    ~Guard() {
        mjCOLLISIONFUNC[mjGEOM_MESH][mjGEOM_MESH] = original;
        installed = nullptr;
    }
    void report(std::ostream &s) const {
        s << "area,calls,skipped,retained,fresh,tests,contacts,mismatch,projections,lower,check\n";
        int j = 0;
        for (const auto &r : tally) {
            s << std::array<const char *, 3>{"pilot", "keys", "fingers"}[j++] << ',';
            r.print(s);
            s << '\n';
            if (r.mistakes)
                throw std::runtime_error("separation verification failed");
        }
    }
};
} // namespace clearance
