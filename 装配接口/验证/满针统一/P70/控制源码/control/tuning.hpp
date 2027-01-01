#pragma once
// No model state or sensor error model belongs in a control packet.
#include <cmath>
#include <array>
namespace connector {
struct Tuning {
#define SETTING(field, value) double field = value;
#define SOURCE(field, value)
#include "fields.hpp"
#undef SOURCE
#undef SETTING

    // The same order is used for the real-time adapter and the replay.
    static constexpr auto members();
    bool finite() const;
};
constexpr auto Tuning::members(){
    struct Field { const char *name; double Tuning::*member; };
    return std::array{
#define SETTING(field, value) Field{#field, &Tuning::field},
#define SOURCE(field, value)
#include "fields.hpp"
#undef SOURCE
#undef SETTING
    };
}
inline bool Tuning::finite() const{
    for(auto field:members()){
        double value=this->*field.member;
        if(!std::isfinite(value)||value<0.)return false;
    }
    return true;
}
} // namespace connector
