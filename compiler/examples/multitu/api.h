#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Image = m::tensor_view<float, 3>;
using m::Shape;

// One declaration per shared library, also included by its producer.
m::Result orient(Image interleaved, Image planar,
                 Shape height, Shape width, Shape channels) noexcept;
m::Result choose(Image planar, Image threshold, Image fallback, Image scores, Image output,
                 Shape channels, Shape height, Shape width, Shape fallback_h, Shape fallback_w,
                 float gain, float noise) noexcept;

// Ordinary C++ in a different translation unit from main.
m::Observation step(Image interleaved, Image planar) noexcept;
