#pragma once

#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Panel = m::tensor_view<float, 5>;
using Weights = m::tensor_view<float, 3>;
using Energy = m::tensor_view<float, 4>;
using Scalar = m::tensor_view<float, 0>;

m::Result panel_energy(Panel x, Panel y, Weights weights, float scale,
                       Energy out, Scalar total,
                       Shape a, Shape b, Shape r, Shape c, Shape d) noexcept;
