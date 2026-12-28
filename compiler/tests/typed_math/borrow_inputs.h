#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Cube = m::tensor_view<float, 3>;
using Matrix = m::tensor_view<float, 2>;
using Vector = m::tensor_view<float, 1>;
using Scalar = m::tensor_view<float, 0>;
using m::Shape;

m::Result pipeline(Cube, Cube, Matrix, Matrix, Matrix, Matrix, Matrix, Vector,
                   Scalar, Matrix, Shape, Shape, Shape, Shape, Shape) noexcept;
