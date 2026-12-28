#ifndef ITERATE_LIBRARY_API_H
#define ITERATE_LIBRARY_API_H

#include <matcore/region.h>

namespace m = matcore::mdsl;
using Cell = m::tensor_view<float, 0>;

// Supply -x for a reciprocal of x. Steps after the checkpoint are additional.
m::Result refine_reciprocal(Cell seed, Cell negative_divisor,
                            m::Shape first_steps, m::Shape extra_steps,
                            Cell checkpoint, Cell output) noexcept;

#endif
