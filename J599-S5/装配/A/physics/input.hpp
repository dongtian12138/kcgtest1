// Rigid model interface and scenario schema. A row of synthetic perturbations
// initializes the plant and measurement process. It cannot be passed as Sample.
#pragma once
#include "../control/monitor.hpp"
#include <string>
#include <vector>
#include <random>
#include <sstream>
#include <stdexcept>
namespace research {
using Vec = connector::Six;
constexpr double rad = connector::deg;
inline constexpr char schema[] =
    "id,policy,seed,x,y,ez,tx,ty,yaw,mu,noise,white,drift,cable,drag,delay,quant,tq,span,travel,yaw_"
    "speed,goal,budget,log,drift_amp,flex,torque_bias,offset_sensor,cadence,tdelay,txbias,tybias,tzbias,"
    "com,twist_bias,average,axial_k,axial_bias,roll_damping,ft_force_res,ft_torque_res,image_x,image_y"
#define SETTING(field, value) "," #field
#define SOURCE SETTING
#include "../control/fields.hpp"
#undef SOURCE
#undef SETTING
;
struct Trial : connector::Tuning {
    std::string id, policy;
    std::uint64_t seed;
    double x, y, ez, tx, ty, yaw, mu, noise, white, drift, cable, drag, delay, quant, tq, span, travel,
        yaw_speed, goal, budget;
    int log;
    double drift_amp, flex, torque_bias, offset_sensor, cadence, tdelay, txbias, tybias, tzbias, com,
        twist_bias;
    int average;
    double axial_k, axial_bias, roll_damping, ft_force_res, ft_torque_res;
    double image_x = 0., image_y = 0.;
#define SETTING(field, value)
#define SOURCE(field, value) double field;
#include "../control/fields.hpp"
#undef SOURCE
#undef SETTING
    explicit Trial(std::string line) {
        if (std::count(line.begin(), line.end(), ',') !=
            std::count(std::begin(schema), std::end(schema), ','))
            throw std::runtime_error("wrong column count");
        for (auto &x : line)
            if (x == ',')
                x = ' ';
        std::istringstream s(line);
        if (!(s >> id >> policy >> seed >> x >> y >> ez >> tx >> ty >> yaw >> mu >> noise >> white >> drift >>
              cable >> drag >> delay >> quant >> tq >> span >> travel >> yaw_speed >> goal >> budget >> log >>
              drift_amp >> flex >> torque_bias >> offset_sensor >> cadence >> tdelay >> txbias >> tybias >>
              tzbias >> com >> twist_bias >> average >> axial_k >> axial_bias >> roll_damping >>
              ft_force_res >> ft_torque_res >> image_x >> image_y
#define SETTING(field, value) >> field
#define SOURCE SETTING
#include "../control/fields.hpp"
#undef SOURCE
#undef SETTING
            ))
            throw std::runtime_error("incomplete trial " + id);
        if (!(std::hypot(image_x, image_y) <= 1.7))
            throw std::runtime_error("outside optical capture range");
        std::string extra;
        if ((s >> extra) ||
            id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") !=
                std::string::npos ||
            mu <= 0 || mu > 2 || std::abs(ez) > 1.4 || std::abs(tx) > 6. || std::abs(ty) > 6. ||
            std::abs(yaw) > 180. || goal < 1.5 || goal > 7.85 || span < .5 || span > 180 || budget <= 0 ||
            budget > 3600 || cadence < 0 || cadence > .25 || delay < 0 || delay > .5 || tdelay < 0 ||
            tdelay > .5 || average < 0 || average > 1 || log < 0 || log > 2 || quant < 0 || tq < 0 ||
            ft_force_res < 0 || ft_torque_res < 0 || axial_k < 0 || cable < 0 || flex < 0 ||
            roll_damping < 0 || noise < 0 || white < 0)
            throw std::runtime_error("invalid trial " + id);
    }
};
inline double quant(double y, double res) { return res > 0 ? res * std::round(y / res) : y; }
} // namespace research
