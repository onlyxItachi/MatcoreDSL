#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Signal = m::tensor_view<float, 5>;
using Totals = m::tensor_view<float, 4>;
using Shape = m::Shape;

m::Result exposure(Signal signal, Signal checkpoint, Totals totals,
                   Shape a, Shape b, Shape k, Shape d, Shape e,
                   Shape count1, float rate1, Shape count2, float rate2) noexcept;
