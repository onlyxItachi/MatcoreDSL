#pragma once
#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Shape;
using Batch = m::tensor_view<float, 4>;
using Scores = m::tensor_view<float, 3>;

m::Result sdkChainS(Batch, Batch, Scores, Shape, Shape, Shape, Shape, Shape) noexcept;
m::Result sdkChainT(Batch, Batch, Scores, Shape, Shape, Shape, Shape, Shape) noexcept;
m::Result sdkChainU(Batch, Batch, Scores, Shape, Shape, Shape, Shape, Shape) noexcept;
m::Result sdkChainV(Batch, Batch, Scores, Shape, Shape, Shape, Shape, Shape) noexcept;
