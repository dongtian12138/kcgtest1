#pragma once
#include "input.hpp"
namespace research {
struct Sensor {
    const Trial &a;
    const std::vector<float> &noise;
    double dt;
    std::mt19937_64 rng;
    std::normal_distribution<double> normal;
    double heading;
    int first, lag, cadence, delay, period;
    std::vector<Vec> frames, positions;
    Vec bias{}, q{}, measured{}, sum{};
    Sensor(const Trial &t, const std::vector<float> &trace, double step)
        : a(t), noise(trace), dt(step), rng(t.seed) {
        period = std::max(1, int(std::lround(dt * 960.)));
        first = rng() % (noise.size() / 6);
        heading = 2 * 3.14159265358979323846 * std::uniform_real_distribution<double>(0., 1.)(rng);
        lag = std::lround(t.delay / dt);
        delay = std::lround(t.tdelay / dt);
        cadence = std::max(1, int(std::lround(t.cadence / dt)));
        frames.resize(lag + 1);
        positions.resize(delay + 1);
        for (int i = 0; i < 6; i++)
            bias[i] = a.drift * normal(rng) * (i < 3 ? 1. : 10.);
    }
    void measure(int k, const Vec &motion, const Vec &raw) {
        int j = (first + int(k * dt * 960. + 1.e-8)) % (noise.size() / 6);
        for (int i = 0; i < 6; i++) {
            positions[k % (delay + 1)][i] = quant(motion[i], i < 3 ? a.quant : a.tq * rad);
            // Causal box average when the archived 960 Hz residual is faster than the plant.
            const int size = int(noise.size() / 6);
            double residual = 0.;
            for (int z = 0; z < period; z++)
                residual += noise[6 * ((j + size - z) % size) + i];
            const double v = raw[i] + a.noise * a.residual_scale * residual / period + bias[i] +
                             (a.white > 0 ? normal(rng) * a.white * (i < 3 ? 1. : 10.) : 0.);
            frames[k % (lag + 1)][i] = quant(v, i < 3 ? a.ft_force_res : a.ft_torque_res);
        }
        if (a.average) {
            // Integrate only frames already delivered. At most one block of extra latency.
            const auto &v = frames[(k + 1) % (lag + 1)];
            for (int i = 0; i < 6; i++)
                sum[i] += v[i];
            if ((k + 1) % cadence == 0) {
                q = positions[(k + 1) % (delay + 1)];
                for (int i = 0; i < 6; i++) {
                    measured[i] = sum[i] / cadence;
                    sum[i] = 0.;
                }
            }
        } else if (k % cadence == 0) {
            q = positions[(k + 1) % (delay + 1)];
            measured = frames[(k + 1) % (lag + 1)];
        }
    }
};
} // namespace research
