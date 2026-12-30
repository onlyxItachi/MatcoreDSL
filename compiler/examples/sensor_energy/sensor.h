#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Capture = m::tensor_view<float, 6>;
using Offset = m::tensor_view<float, 2>;
using Energy = m::tensor_view<float, 5>;
using Total = m::tensor_view<float, 0>;

m::Result sensor_energy(Capture left, Capture right, Offset calibration,
                        Energy energy, Total total, Shape devices, Shape shots,
                        Shape rows, Shape cols, Shape bands, Shape taps,
                        Shape offset_rows, Shape offset_cols) noexcept;
