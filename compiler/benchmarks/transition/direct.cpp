#include "client.h"

#include <algorithm>
#include <cstring>

#pragma STDC FP_CONTRACT OFF

// Separate from checked.cpp so the column loop can vectorize under the
// caller's default FP environment. No reassociation of a dot product.
extern "C" void directTransition(const float *x, const float *a, float *y,
                                 float *scratch, Shape h, Shape k, Shape count) noexcept {
  if (!h || !k)
    return;
  if (!count) {
    std::memcpy(y, x, h * k * sizeof(float));
    return;
  }

  // Right multiplication never mixes rows. Finish all trips for one row
  // before reusing its spare, choosing parity to finish in Y without a copy.
  for (Shape i = 0; i < h; ++i) {
    const float *state = x + i * k;
    for (Shape remaining = count; remaining; --remaining) {
      float *next = (remaining & 1) ? y + i * k : scratch;
      std::fill_n(next, k, 0.0f);
      for (Shape p = 0; p < k; ++p) {
        const float coefficient = state[p];
        const float *row = a + p * k;
        for (Shape j = 0; j < k; ++j) {
          const float product = coefficient * row[j];
          next[j] += product;
        }
      }
      state = next;
    }
  }
}
