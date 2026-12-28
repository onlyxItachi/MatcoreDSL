#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using Samples = m::tensor_view<float, 4>;
using Pairs = m::tensor_view<float, 6>;
using Pooled = m::tensor_view<float, 5>;

m::Result acoustic_gram(Samples input, Pairs pairs, Pooled pooled,
                        m::Shape rooms, m::Shape frames,
                        m::Shape mics, m::Shape bands) noexcept;
