#include "client.h"

#pragma STDC FP_CONTRACT OFF

// Compute-only control: disjoint dense ranges, caller-installed default FP.
// Keep this TU separate from the checked arm's environment changes.
extern "C" void directFour(const float *x, float *y, Shape elements,
                           float offset) noexcept {
  for (Shape i = 0; i < elements; ++i) {
    float state = x[i];
    for (unsigned step = 0; step < 4; ++step) {
      const float square = state * state;
      state = square + offset;
    }
    y[i] = state;
  }
}
