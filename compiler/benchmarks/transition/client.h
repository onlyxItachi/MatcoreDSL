#pragma once
#include "api.h"
#include <memory>
#include <vector>

using Vec = std::vector<float>;

struct Snapshot {
  Vec values;
  Shape h, k;
};

struct Checked {
  std::shared_ptr<const Snapshot> observation;
  Shape completed = 0, effect = 0, failed = 0;
  m::Error error = m::Error::ok;
  bool published = false;
};

Checked checkedTransition(Matrix x, Matrix a, Matrix y, Shape h, Shape k,
                          Shape count) noexcept;

// Unchecked: disjoint, representable row-major X/Y (h*k), A (k*k) and
// scratch (k floats for count > 1). Empty states touch no buffers.
// Caller installs nearest-even, masked exceptions and gradual underflow.
extern "C" void directTransition(const float *x, const float *a, float *y,
                                 float *scratch, Shape h, Shape k, Shape count) noexcept;
