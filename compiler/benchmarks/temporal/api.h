#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Grid = m::tensor_view<float, 4>;

m::Result advanceN(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceU(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceF(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceL(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceR(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceV(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceP(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
m::Result advanceB(Grid X, Grid Y, Shape a, Shape b, Shape c, Shape d, float offset, Shape count) noexcept;
