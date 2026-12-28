#pragma once
#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Shape;
using Matrix = m::tensor_view<float, 2>;
using Vector = m::tensor_view<float, 1>;
using Scalar = m::tensor_view<float, 0>;

m::Result sdkBilinearH(Matrix, Vector, Vector, Scalar, Shape, Shape, Shape, Shape) noexcept;
m::Result sdkBilinearP(Matrix, Vector, Vector, Scalar, Shape, Shape, Shape, Shape) noexcept;
