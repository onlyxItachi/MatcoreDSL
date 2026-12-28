#include "client.h"

void direct_gemv(const float *a, const float *x, float *y, Shape rows, Shape k) noexcept {
  for (Shape i = 0; i < rows; ++i) {
    float total = 0;
    for (Shape j = 0; j < k; ++j) total += a[i*k+j] * x[j];
    y[i] = total;
  }
}

float direct_dot(const float *a, const float *x, Shape k) noexcept {
  float total = 0;
  for (Shape j = 0; j < k; ++j) total += a[j] * x[j];
  return total;
}
