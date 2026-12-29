#ifndef ITERATE_POWER_H
#define ITERATE_POWER_H

#include <matcore/region.h>

namespace m = matcore::mdsl;
using Matrix = m::tensor_view<float, 2>;

// Starting at A, advance by strict right multiplication. Expose the
// first power in place, then take additional steps with the original A.
m::Result advance_power(Matrix a, m::Shape n, m::Shape first, m::Shape extra,
                        Matrix destination) noexcept;

#endif
