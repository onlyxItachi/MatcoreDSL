#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Bank = m::tensor_view<float, 3>;
using Matrix = m::tensor_view<float, 2>;

m::Result pipeline(Matrix basis, Bank samples, Matrix ring, Bank checkpoint,
                   Matrix response, Bank output, Shape k, Shape rows, Shape batches,
                   Shape bands, Shape channels, Shape from, Shape to, Shape inputs,
                   Shape outputs, Shape shifts, Shape passes) noexcept;
