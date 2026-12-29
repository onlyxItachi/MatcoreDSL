#pragma once
#include "api.h"
#include <memory>
#include <vector>

using Vec = std::vector<float>;

struct Snapshot {
  Vec values;
  Shape a, b, c, d;
};

struct Checked {
  std::shared_ptr<const Snapshot> observation;
  Shape completed = 0, effect = 0, failed = 0;
  m::Error error = m::Error::ok;
  bool published = false;
};

Checked checkedFour(Grid, Grid, Shape, Shape, Shape, Shape, float offset) noexcept;
extern "C" void directFour(const float *, float *, Shape elements, float offset) noexcept;
