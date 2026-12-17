#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Signal = m::tensor_view<float,3>;
using Filters = m::tensor_view<float,2>;
using Scalar = m::tensor_view<float,0>;
m::Result pipeline(Signal, Filters, Signal, Scalar, Scalar, Scalar,
                   m::Shape, m::Shape, m::Shape, m::Shape, m::Shape) noexcept;
