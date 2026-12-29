#pragma once

#include "api.h"

#include <memory>
#include <vector>

using Vec = std::vector<float>;

// Arm C owns its observation independently of the destination and result.
struct Snapshot {
  Vec values;
  Shape b, h, d;
};

struct Checked {
  std::shared_ptr<const Snapshot> observation;
  Shape completed = 0, effect = 0, failed = 0;
  m::Error error = m::Error::ok;
  bool published = false;
};

Checked checkedChain(Batch, Batch, Scores, Shape, Shape, Shape, Shape, Shape) noexcept;

// Both leaves live in direct.cpp; keep these calls out of the FP setup TU.
extern "C" {
void mapped(const float *, const float *, float *, Shape) noexcept;
void ordered_sum(const float *, float *, Shape, Shape, Shape) noexcept;
}
