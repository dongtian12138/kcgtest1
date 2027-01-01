#pragma once
#include "device.hpp"
#include "rod.hpp"
#include "coupling.hpp"
#include "kit_load.hpp"
#include "pressure.hpp"
#include <array>
#include <vector>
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
    int wrist, tool, shell, table, ring, band = -1;
    std::vector<int> tip;
    double dt;
    int hz;
    explicit Topology(const mjModel *m) : tip(m->ngeom, -1) {
        auto id = [&](const char *s) { return mj_name2id(m, mjOBJ_BODY, s); };
        wrist = id("frozen_hand");
        tool = id("instrumented_tool");
        shell = id("socket");
        table = id("plate");
        ring = id("ring");
        if (m->ngeom <= 0 || min({wrist, tool, shell, table}) < 1 || m->nu != 11 || m->nv < 29 ||
            m->nv > 29 || m->neq != 4 || m->nsensordata != 6)
            throw std::runtime_error("rig model mismatch");
        dt = m->opt.timestep;
        hz = int(std::lround(1. / dt));
        if (abs(dt * hz - 1) > 1e-8 || hz % 240 != 0)
            throw std::runtime_error("timing configuration");
        band = mj_name2id(m, mjOBJ_GEOM, "seat");
        for (int i = 0; i < m->ngeom; i++) {
            const char *g = mj_id2name(m, mjOBJ_GEOM, i);
            tip.at(i) = (g && g[0] == 'f' && g[1] >= '1' && g[1] <= '3') ? g[1] - '1' : -1;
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
            if (b.tip.at(p) >= 0 || b.tip.at(q) >= 0) {
                const int finger = b.tip.at(p) >= 0 ? b.tip.at(p) : b.tip.at(q), h = b.tip.at(p) >= 0 ? q : p;
                if (u==b.shell || v==b.shell) { unexpected++; continue; }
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
    kit::Monitor monitor;
    // Legacy excursion ledger 8:22, spatial rod and full material memory 22:1280.
    double *y;
    loom::Rod flexible;
    // Passive logger. Use native contacts after solving and before accepting
    // the next control command. All magnitudes at the actual solver rate.
    FILE *stream=nullptr,*surface_io=nullptr,*fixture_io=nullptr,*split_io=nullptr;
    FILE *orbitlog=nullptr;
    explicit Tether(double *state) : y(state), flexible(state) {
        if(y[91]==1.){
            const char* path=std::getenv("F_ORBIT_LEDGER");
            if(!path||!(orbitlog=std::fopen(path,"ab")))throw std::runtime_error("orbit output");
        }
        if(auto path=std::getenv("F_LOAD")){
            split_io=std::fopen((std::string(path)+".split").c_str(),"ab");
            fixture_io=std::fopen((std::string(path)+".fixture").c_str(),"ab");
            surface_io=std::fopen((std::string(path)+".contact").c_str(),"ab");
            stream=std::fopen(path,"ab");if(!stream||!surface_io||!fixture_io||!split_io)throw std::runtime_error("digit file");
        }
    }
    ~Tether(){if(split_io)std::fclose(split_io);if(fixture_io)std::fclose(fixture_io);if(surface_io)std::fclose(surface_io);if(stream)std::fclose(stream);if(orbitlog)std::fclose(orbitlog);}
    void observe(const mjModel *m,const mjData *d,const Topology &b){
        if(!stream)return;
        monitor.record(m,d);
        kit::Pressure pressure;
        V3 normal{},ring{},mz{},tangent{},force[3]{};
        const auto h=Pose::body(d,b.tool);
        const auto z=map3(h.r,{0.,0.,1.});
        for(int i=0;i<d->ncon;i++){
            const auto& c=d->contact[i];
            int a=c.geom[0],g=c.geom[1];
            if(a<0||g<0)continue;
            int f=std::max(b.tip.at(a),b.tip.at(g));
            if(f<0)continue;
            int id=m->geom_bodyid[b.tip.at(a)>=0?g:a];
            if(id!=b.ring&&id!=b.tool&&id!=b.shell)continue;
            double w[6]{};mj_contactForce(m,d,i,w);
            R3 R;std::copy_n(c.frame,9,R.data());
            double sign=b.tip.at(a)>=0?.001:-.001;
            auto u=scale(sign,map3(transpose(R),v3(w)));
            if(id==b.shell){
                // One sparse row for each flange contact. Index into digits.f32
                // before adding the current step. Positions correspond to the
                // pre-step pose, d->time marks the end of this step.
                const auto s=Pose::body(d,b.shell);
                const auto invR=transpose(s.r);
                const auto x=map3(invR,minus(v3(c.pos),s.p));
                const auto F=map3(invR,u);
                const auto torque=plus(cross(x,F),map3(invR,scale(sign,map3(transpose(R),v3(w+3)))));
                const auto offset=std::ftell(stream);
                if(offset<0 || offset%(24*sizeof(float))) throw std::runtime_error("fixture stream offset");
                const double rec[]={double(offset/(24*sizeof(float))),d->time,b.dt,double(f),.001*w[0],x[0],x[1],x[2],
                   F[0],F[1],F[2],.001*torque[2],c.dist,double(a),double(g),u[0],u[1],u[2]};
                if(std::fwrite(rec,sizeof(rec),1,fixture_io)!=1)throw std::runtime_error("fixture trace");
                continue;
            }
            auto couple=plus(cross(minus(v3(c.pos),h.p),u),scale(sign,map3(transpose(R),v3(w+3))));
            pressure.add(m,d,f,b.tip.at(a)>=0?a:g,id==b.ring,.001*w[0],c,u,scale(sign,map3(transpose(R),v3(w+3))),h.p,z);
            mz[f]+=mju_dot3(z.data(),couple.data());
            normal[f]+=.001*w[0];
            if(id==b.ring)ring[f]+=.001*w[0];
            tangent[f]+=.001*std::hypot(w[1],w[2]);
            force[f]=plus(force[f],u);
        }
        pressure.write(surface_io,split_io,d);
        float v[24];
        for(int j=0;j<3;++j){
            v[j]=normal[j];v[3+j]=1.e-6*d->actuator_force[j+8];v[6+j]=mz[j];
            v[9+j]=ring[j];v[12+j]=tangent[j];
            for(int k=0;k<3;++k)v[15+3*j+k]=force[j][k];
        }
        if(std::fwrite(v,sizeof(v),1,stream)!=1)throw std::runtime_error("digit write");
    }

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
        const auto load=flexible.advance(m,d,b.tool,h);
        y[10]=1000.*map3(transpose(h.r),load.m)[2];
        V3 lever = map3(h.r, minus(V3{0., 0., 31.00}, v3(m->body_ipos + 3 * b.tool)));
        V3 f = scale(1000.,load.f);
        V3 moment = plus(cross(lever, f), scale(1.e6,load.m));
        // On a captured zero-g worksite an initially free plug must be stowed.
        // A compliant restraint retracts when grasp closure is complete.
        if(m->opt.gravity[2]==0. && d->time<y[5]){
            const auto vel=d->qvel+m->jnt_dofadr[m->body_jntadr[b.tool]];
            const V3 wm=map3(h.r,v3(vel+3));
            const auto ref=loom::getm(y+56);
            const auto x0=minus(scale(1000.,v3(y+65)),scale(31.00,loom::col(ref,2)));
            const auto restore=plus(scale(7000.,minus(x0,h.p)),scale(-25.,v3(vel)));
            auto back=rotation_error(ref,mm(h.r,flexible.clock),1.);
            moment=plus(moment,plus(plus(scale(3.e6,back),scale(-1.e4,wm)),cross(scale(-1.,map3(h.r,v3(m->body_ipos+3*b.tool))),restore)));
            f=plus(f,restore);
        }
        auto forces = d->xfrc_applied + 6 * b.tool;
        std::copy_n(f.begin(), 3, forces);
        std::copy_n(moment.begin(), 3, forces + 3);
        if(y[91]==1.)station_frame::Field(d->time).apply(m,d,b.tool,b.ring,y,orbitlog);
        flexible.touch.apply(m,d,y[91]==1.);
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
            slide = max(slide, abs(d->qpos[28]));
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
