// Write-only tap at the controller boundary. No access to the plant, geometry or clock of the integrator.
// The Python caller seals the stream as a compressed, typed record after the branch ends.
#pragma once
#include <fstream>
#include "../control/grasp.hpp"

namespace study {
struct Capture {
    std::ofstream file;
    void open(const char *name, const connector::Settings &c,const connector::Three& initial) {
        if (!name || !name[0])
            return;
        file.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        file.open(std::string(name) + ".part", std::ios::binary | std::ios::trunc);
        const double values[] = {c.arc,         c.reserve, c.goal,           c.seconds,       c.mm,
                                 c.angle,       c.dt,      double(c.depart), double(c.probe), double(c.turn),
                                 c.speed_deg_s, c.image_x, c.image_y,        double(c.feel)};
        static_assert(std::size(values)==14);
        file.write(reinterpret_cast<const char *>(values), sizeof(values));
        for(auto field:connector::Tuning::members()){
            const double value=c.*field.member;
            file.write(reinterpret_cast<const char*>(&value),sizeof(double));
        }
        file.write(reinterpret_cast<const char*>(initial.data()),3*sizeof(double));
    }
    void add(const connector::Sample &in, const connector::Search &out,const connector::Three& q,
             const connector::Three& fingers) {
        if (!file.is_open())
            return;
        const double row[] = {double(in.tick), in.age,         double(in.valid), in.position[0],
                              in.position[1],  in.position[2], in.position[3],   in.position[4],
                              in.position[5],  in.wrench[0],   in.wrench[1],     in.wrench[2],
                              in.wrench[3],    in.wrench[4],   in.wrench[5], q[0],q[1],q[2], double(out.mode),
                              out.cmd[0],      out.cmd[1],     out.cmd[2],       out.cmd[3],
                              out.cmd[4],      out.cmd[5], fingers[0],fingers[1],fingers[2]};
        file.write(reinterpret_cast<const char *>(row), sizeof(row));
    }
    void finish() {
        if (file.is_open())
            file.close();
    }
};
} // namespace study
