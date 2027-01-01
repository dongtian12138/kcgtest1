// Optional proof of separation for this fixture. Only one simulation thread
// and one top-level call at a time. The original callable remains the default.
#include "empty.hpp"
#include <array>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <cstdint>
extern "C" int enter(mjModel *, mjData *, mjModel *, mjData *, double *, const double *, const char *,
                     const float *, int, double *, const char *, char *, int, double *, int, const double *);
namespace {
template <class Operation>
int integrate(mjModel *m, mjData *d, int choice, uint64_t *report, Operation call) {
    if (choice == 0)
        return call();
    if (choice != 1 && choice != 2)
        throw std::invalid_argument("unknown mode");
    if (d->threadpool || !report || m->opt.enableflags || m->opt.timestep != 1. / 1920.)
        throw std::invalid_argument("requires standard fixture and a single simulation thread");
    clearance::Guard guard(m, choice == 2);
    int rc = call();
    for (const auto &stats : guard.tally) {
        if (stats.mistakes)
            throw std::runtime_error("collision audit disagreed");
        report[0] += stats.calls;
        report[1] += stats.skip;
        report[2] += stats.contacts;
        report[3] += stats.samples;
        report[4] += stats.reuse;
    }
    return rc;
}
} // namespace
extern "C" int seek_path(mjModel *m, mjData *d, mjModel *mk, mjData *k, double *wire, const double *estimate,
                         const char *line, const float *v, int count, double *score, const char *path,
                         char *result, int size, double *positions, int capacity, int choice,
                         uint64_t *report, const double *elbow) {
    try {
        return integrate(m, d, choice, report, [&]() {
            return enter(m, d, mk, k, wire, estimate, line, v, count, score, path, result, size, positions,
                         capacity, elbow);
        });
    } catch (const std::exception &e) {
        std::snprintf(result, size, "%s", e.what());
        return -77;
    }
}
