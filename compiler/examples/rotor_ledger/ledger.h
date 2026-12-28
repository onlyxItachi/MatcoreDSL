#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Speeds = m::tensor_view<float, 4>; // trial, station, tick, rotor
using Belt = m::tensor_view<float, 2>;   // station, tick
using Ledger = m::tensor_view<float, 3>; // trial, station, rotor

m::Result rotor_ledger(Speeds speeds, Belt belt, Ledger work, Ledger reserve,
                       Ledger balance, m::Shape trials, m::Shape stations,
                       m::Shape ticks, m::Shape rotors, m::Shape belt_stations,
                       m::Shape belt_ticks, float drag_dt) noexcept;
