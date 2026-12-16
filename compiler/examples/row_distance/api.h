#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Matrix = m::tensor_view<float, 2>;
using Vector = m::tensor_view<float, 1>;

m::Result row_distance(Matrix points, Vector reference, Vector distances,
                       Shape rows, Shape columns, Shape length) noexcept;
