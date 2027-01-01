// Completely standalone. Inputs are controller settings and delivered sensor samples.
// No expected actions, simulation, initial pose, environment or final answer enter this translation unit.
#include "grasp.hpp"
#include <iostream>

template <size_t N> bool read_block(double (&data)[N]) {
    return bool(std::cin.read(reinterpret_cast<char *>(data), sizeof(data)));
}
int main() {
    static_assert(sizeof(double) == 8);
    double v[14+connector::Tuning::members().size()];
    if (!read_block(v) || v[7] < -1 || v[7] > 1 || !std::isfinite(v[7]))
        return 1;
    if (std::floor(v[7]) != v[7] || v[8] != 1. || v[9] != 1.)
        return 1;
    connector::Settings c;
    c.arc = v[0];
    c.reserve = v[1];
    c.goal = v[2];
    c.seconds = v[3];
    c.mm = v[4];
    c.angle = v[5];
    c.dt = v[6];
    c.depart = int(v[7]);
    c.probe = v[8] != 0.;
    c.turn = v[9] != 0.;
    c.speed_deg_s = v[10];
    c.image_x = v[11];
    c.image_y = v[12];
    using Setting = connector::Settings;
    if (!(v[13] == Setting::Pressure || v[13] == Setting::TorqueReturn || v[13] == Setting::Wait ||
          v[13] == Setting::FixedHeight || v[13] == Setting::Inset))
        return 4;
    c.feel = int(v[13]);
    std::size_t index=14;
    for(auto field:connector::Tuning::members())c.*field.member=v[index++];
    connector::Search run(c);
    int k = 0;
    double rise = -1., at_rest = -1.;
    connector::GraspGuard fingers;
    double u[3];
    if(!read_block(u))return 4;
    fingers.begin(u);
    double route[1];
    if(!read_block(route)||(route[0]!=0. && route[0]!=1.))return 4;
    run.screened_axis=route[0]>0.;
    double r[18];
    while (read_block(r)) {
        if (run.done() || r[0] != k || (r[2] != 0. && r[2] != 1.))
            return 2;
        run.step({{r[3], r[4], r[5], r[6], r[7], r[8]},
                  {r[9], r[10], r[11], r[12], r[13], r[14]},
                  r[1],
                  k++,
                  r[2] != 0.});
        fingers.observe(run,{r[15],r[16],r[17]});
        if (run.proof && rise < 0.)
            rise = k * c.dt;
        if (run.declared > 0. && at_rest < 0. && std::abs(run.spin) < .001 * connector::deg)
            at_rest = k * c.dt;
        const double y[] = {double(run.mode), run.cmd[0], run.cmd[1], run.cmd[2],
                            run.cmd[3],       run.cmd[4], run.cmd[5],fingers.command[0],fingers.command[1],fingers.command[2]};
        std::cout.write(reinterpret_cast<const char *>(y), sizeof(y));
    }
    if (std::cin.gcount() != 0 || !std::cin.eof())
        return 3;
    // Output-only event times reconstructed without access to the plant archive.
    const double events[] = {run.first,
                             run.begin,
                             run.detected,
                             double(run.direct),
                             double(run.proof),
                             double(run.witness),
                             run.stroke_at,
                             run.declared,
                             run.fall_at,
                             rise,
                             run.reversal,
                             double(run.reversed),
                             double(run.soft_edges),
                             double(run.stroke_bins),
                             at_rest};
    std::cout.write(reinterpret_cast<const char *>(events), sizeof(events));
    std::cout << run.result;
    return std::cout.good() ? 0 : 4;
}
