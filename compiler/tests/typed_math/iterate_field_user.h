#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Image = m::tensor_view<float, 3>;
using m::Shape;

m::Result pipeline(Image opacity, Image checkpoint, Image background, Image output, Image probe,
                   Shape h, Shape w, Shape c, Shape bh, Shape bw, Shape bc,
                   Shape ph, Shape pw, Shape pc, Shape extra, Shape stacks,
                   Shape singles, Shape trial) noexcept;
