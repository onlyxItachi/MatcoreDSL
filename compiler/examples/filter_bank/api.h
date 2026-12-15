#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Field = m::tensor_view<float,4>;
using Filters = m::tensor_view<float,3>;
using Map = m::tensor_view<float,5>;
using Table = m::tensor_view<float,2>;

m::Result score(Field samples, Filters weights, Table target, Map predictions, Table loss,
                Shape scenes, Shape bands, Shape rows, Shape cols, Shape banks,
                Shape channels, Shape taps, Shape targetBanks, Shape targetChannels) noexcept;
