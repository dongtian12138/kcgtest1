// Rigid transforms extracted from J35 M2 for the isolated component gauge.
// Kept under this name so the frozen model headers can be used byte for byte.
#pragma once
#include <mujoco/mujoco.h>
#include <cmath>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <stdexcept>
namespace research {
constexpr double rad=3.14159265358979323846/180.;
using V3 = std::array<double, 3>;
using R3 = std::array<double, 9>;
inline V3 cross(const V3 &a, const V3 &b) {
    V3 c;
    mju_cross(c.data(), a.data(), b.data());
    return c;
}
inline V3 plus(const V3 &a, const V3 &b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 minus(const V3 &a, const V3 &b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 scale(double s, const V3 &v) { return {s * v[0], s * v[1], s * v[2]}; }
inline V3 v3(const double *p) { return {p[0], p[1], p[2]}; }
inline R3 transpose(const R3 &a) { return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}; }
inline V3 map3(const R3 &r, const V3 &p) {
    V3 v;
    mju_mulMatVec3(v.data(), r.data(), p.data());
    return v;
}
inline R3 mm(const R3 &a, const R3 &b) {
    R3 r;
    mju_mulMatMat(r.data(), a.data(), b.data(), 3, 3, 3);
    return r;
}
inline R3 angles(double x, double y, double z) {
    double u = std::cos(x), v = std::sin(x), w = std::cos(y), p = std::sin(y), s = std::cos(z),
           t = std::sin(z);
    return {
        w * s, -w * t, p, u * t + v * p * s, u * s - v * p * t, -v * w, v * t - u * p * s, v * s + u * p * t,
        u * w};
}
struct Pose {
    R3 r;
    V3 p;
    V3 apply(V3 x) const { return plus(map3(r, x), p); }
    Pose inverse() const {
        R3 T = transpose(r);
        return {T, scale(-1., map3(T, p))};
    }
    Pose operator*(const Pose &x) const { return {mm(r, x.r), apply(x.p)}; }
    static Pose body(const mjData *d, int id) {
        Pose p{};
        p.p = v3(d->xpos + 3 * id);
        std::copy_n(d->xmat + 9 * id, 9, p.r.begin());
        return p;
    }
};
}
