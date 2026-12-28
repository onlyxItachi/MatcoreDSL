#pragma once
#include "api.h"
#include <memory>
#include <vector>

using Vec = std::vector<float>;
using Snapshot = std::shared_ptr<const Vec>;
struct Checked {
  Snapshot observation;
  Shape completed = 0, effect = 0, failed = 0;
  m::Error error = m::Error::ok;
  bool published = false;
};
Checked checkedBilinear(Matrix, Vector, Vector, Scalar, Shape, Shape, Shape, Shape) noexcept;
extern "C" {
void direct_gemv(const float *, const float *, float *, Shape, Shape) noexcept;
float direct_dot(const float *, const float *, Shape) noexcept;
}
