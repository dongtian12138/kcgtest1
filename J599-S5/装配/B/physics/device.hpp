// Research-only adapters to the fixed simulator input/output contract.
#pragma once
#include "robot.hpp"
#include "adapter.hpp"
#include "sample.hpp"
#include "evaluate.hpp"
#include <optional>
#include <map>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <iomanip>
namespace study {
using namespace research;
struct Start {
    double q[7] = {};
    Pose estimated, actual, socket;
};
using Table = std::map<std::string, Start>;
inline Table read_table(const std::string &filename) {
    Table table;
    if (filename == "-")
        return table;
    std::ifstream in(filename);
    std::string row, h = "id";
    for (int j = 0; j < 7; j++)
        h += ",q" + std::to_string(j + 1);
    for (auto field : {"estimated", "actual", "socket"})
        for (int j = 0; j < 12; j++)
            h += "," + std::string(field) + std::to_string(j);
    auto clean = [](std::string &v) {
        if (!v.empty() && v.back() == '\r')
            v.pop_back();
    };
    if (!std::getline(in, row))
        throw std::runtime_error("no initial conditions");
    clean(row);
    if (row != h)
        throw std::runtime_error("state columns");
    while (std::getline(in, row)) {
        clean(row);
        if (row.empty())
            continue;
        if (std::count(row.begin(), row.end(), ',') != 43)
            throw std::runtime_error("incomplete state");
        std::replace(row.begin(), row.end(), ',', ' ');
        std::istringstream s(row);
        Start st{};
        std::string id;
        s >> id;
        for (double &v : st.q)
            if (!(s >> v) || !std::isfinite(v))
                throw std::runtime_error("joint state");
        for (auto x : {&st.estimated, &st.actual, &st.socket}) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++)
                    s >> x->r[3 * j + k];
                s >> x->p[j];
            }
            if (!s || !std::all_of(x->r.begin(), x->r.end(), [](double v) { return std::isfinite(v); }) ||
                !(mju_norm3(x->p.data()) < 2000.))
                throw std::runtime_error("invalid frame");
            R3 check = mm(x->r, transpose(x->r));
            for (int k = 0; k < 9; k++)
                if (std::abs(check[k] - (k % 4 == 0)) > 1.e-7)
                    throw std::runtime_error("non-rigid pose");
            if (mju_dot3(cross(v3(x->r.data()), v3(x->r.data() + 3)).data(), x->r.data() + 6) < .99999)
                throw std::runtime_error("reflected pose");
        }
        if (!table.emplace(id, st).second)
            throw std::runtime_error("duplicate pose");
    }
    if (table.empty())
        throw std::runtime_error("no starts");
    return table;
}
// Build two different models ONCE at reset. Kinematics, bias removal and all control
// use only the estimated grasp. The plant carries the independent true grasp.
inline void reset(mjModel *m, mjData *d, const Pose &h, const double *q) {
    int id = mj_name2id(m, mjOBJ_BODY, "instrumented_tool");
    std::copy_n(h.p.data(), 3, m->body_pos + 3 * id);
    mju_mat2Quat(m->body_quat + 4 * id, h.r.data());
    std::copy_n(q, 7, m->key_qpos);
    std::copy_n(q, 7, m->key_ctrl);
    mj_setConst(m, d);
    mj_resetDataKeyframe(m, d, 0);
}
inline double data_age(int k, const Sensor &s) {
    int c = s.cadence;
    int stale = (s.a.average ? (k + 1) : k) % c;
    return (stale + std::max(s.delay, s.lag + (s.a.average ? c - 1 : 0))) * s.dt;
}
struct Extra {
    double tail = 1e3, front = 1e3, hold_radius = 0., peak_pos = 0., max_speed = 0., yaw_path = 0.;
    double max_z = 0., max_xy = 0., max_tilt = 0., max_turn = 0., obs_age = 0., max_joint = 0.,
           joint_margin = 1e3;
    double tip = 1e3, peak_axial_speed = 0., peak_planar_speed = 0.;
    double force_mx = 0.;
    int above = 0, travel = 0;
    Vec last{}, last_target{};
    void observe(const mjModel *m, const mjData *d, const Engine &c, const Vec &truth, const Vec &move,
                 const Vec &measured, double age, double dt, int ticks) {
        if (ticks > 1) {
            const double speed = std::abs(move[5] - last[5]) / (rad * dt);
            yaw_path += std::abs(move[5] - last[5]) / rad;
            max_speed = std::max(max_speed, speed);
            above += speed > .5 + 1.e-6;
            peak_axial_speed = std::max(peak_axial_speed, std::abs(move[2] - last[2]) / dt);
            peak_planar_speed =
                std::max(peak_planar_speed, std::hypot(move[0] - last[0], move[1] - last[1]) / dt);
        }
        auto &a = c.cmd();
        max_z = std::max(max_z, std::abs(a[2] - last_target[2]) / dt);
        max_xy = std::max(max_xy, std::hypot(a[0] - last_target[0], a[1] - last_target[1]) / dt);
        max_tilt = std::max(max_tilt, std::hypot(a[3] - last_target[3], a[4] - last_target[4]) / dt);
        max_turn = std::max(max_turn, std::abs(a[5] - last_target[5]) / (rad * dt));
        last_target = a;
        last = move;
        peak_pos = std::max(peak_pos, std::abs(move[5]) / rad);
        obs_age = std::max(obs_age, age);
        force_mx = std::max(force_mx, std::abs(measured[5]));
        const auto *limits = m->numeric_data + m->numeric_adr[mj_name2id(m, mjOBJ_NUMERIC, "soft_rad")];
        for (int j = 0; j < 7; j++) {
            max_joint = std::max(max_joint, std::abs(d->actuator_force[j] + d->qfrc_applied[j]) * 1e-6);
            joint_margin = std::min(
                joint_margin, std::min(d->qpos[j] - limits[2 * j], limits[2 * j + 1] - d->qpos[j]) / rad);
        }
        if (c.hold()) {
            const Pose p = Pose::from(truth);
            for (const auto &key : geometry::keys)
                for (int i = 0; i < key.nv; i++) {
                    V3 x = p.apply(v3(key.v[i]));
                    tail = std::min(tail, -x[2]);
                    front = std::min(front, x[2]);
                }
            hold_radius = std::max(hold_radius, std::hypot(truth[0], truth[1]));
        }
    }
    template <class Output> void write(Output &o, const Engine &c) const {
        o << ',' << (tail > 999. ? 0. : tail) << ',' << (front > 999. ? 0. : -front) << ',' << hold_radius
          << ',' << max_speed << ',' << above << ',' << peak_pos << ',' << yaw_path << ',' << peak_axial_speed
          << ',' << peak_planar_speed << ',' << max_z << ',' << max_xy << ',' << max_tilt << ',' << max_turn
          << ',' << obs_age << ',' << force_mx << ',' << max_joint << ',' << joint_margin << ','
          << (.76 - c.instance.plateau) << ',' << c.instance.plateau;
    }
};
constexpr const char extra_cols[] =
    "tail_mm,front_mm,max_hold_r,actual_spin_deg_s,above_half,peak_spin_deg,spin_path_deg,instant_z_mm_s,"
    "instant_xy_mm_s,cmd_z_mm_s,cmd_xy_mm_s,cmd_tilt_rad_s,cmd_yaw_deg_s,max_age_s,measured_mz,max_total_"
    "nm,actual_margin_deg,reset_mm,plateau_mm";
} // namespace study
