#pragma once
#include <matcore/region.h>

// Ordinary host declaration of the separately compiled region. No ATen
// headers or implementation details cross this boundary.
matcore::mdsl::Result pipeline(matcore::mdsl::tensor_view<float, 4> input,
                               matcore::mdsl::tensor_view<float, 4> target,
                               matcore::mdsl::tensor_view<float, 4> loss,
                               matcore::mdsl::Shape n, matcore::mdsl::Shape c,
                               matcore::mdsl::Shape h, matcore::mdsl::Shape w) noexcept;
