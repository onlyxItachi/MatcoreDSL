#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Grid = m::tensor_view<float, 3>;
using Matrix = m::tensor_view<float, 2>;
using m::Shape;

m::Result pipeline(Grid mass, Matrix vertical, Matrix horizontal, Grid forecast,
                   Grid reward, Grid score, Matrix alternate,
                   Shape h, Shape groups, Shape w, Shape yr, Shape yc, Shape xr, Shape xc,
                   Shape rh, Shape rw, Shape ar, Shape ac,
                   Shape dy, Shape dx, Shape bx, Shape by, Shape trial) noexcept;
