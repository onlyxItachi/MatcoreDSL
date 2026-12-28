#pragma once
#include <matcore/region.h>
namespace m = matcore::mdsl;
using Cube = m::tensor_view<float, 3>;
using Plane = m::tensor_view<float, 2>;
using m::Shape;

m::Result pipeline(Cube, Cube, Plane, float, Plane, Plane, Plane,
                   Shape, Shape, Shape, Shape, Shape) noexcept;
