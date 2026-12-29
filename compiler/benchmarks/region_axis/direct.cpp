#include "client.h"

void mapped(const float *x, const float *y, float *q, Shape n) noexcept {
  for (Shape i = 0; i < n; ++i) {
    const float p = x[i] - y[i];
    q[i] = p * p;
  }
}

// Contiguous feature strips with increasing row order per output.
void ordered_sum(const float *q, float *out, Shape b, Shape r, Shape lanes) noexcept {
  for (Shape i = 0; i < b; ++i)
    for (Shape j = 0; j < r; ++j)
      for (Shape k = 0; k < lanes; ++k)
        out[i * lanes + k] += q[(i * r + j) * lanes + k];
}
