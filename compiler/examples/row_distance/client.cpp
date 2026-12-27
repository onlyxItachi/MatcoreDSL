#include "api.h"

#include <cstdio>
#include <cstring>

namespace {
bool check(Shape rows, Shape columns, Shape length) {
  float points[]{2, 4, 8, 4097, 3, 4};
  float reference[]{1, 2, 3};
  float distances[]{-1, -1};
  float expected[]{-1, -1};

  // Independent scalar oracle: one f32 subtraction, square and addition per column.
  if (columns == length) {
    for (Shape i = 0; i < rows; ++i) {
      float sum = 0;
      for (Shape j = 0; j < columns; ++j) {
        float d = points[i * columns + j] - reference[j];
        sum = sum + d * d;
      }
      expected[i] = sum;
    }
  }

  auto result = row_distance({points, {rows, columns}, 6}, {reference, {length}, 3},
                             {distances, {rows}, 2, m::Access::read_write},
                             rows, columns, length);
  if (std::memcmp(distances, expected, sizeof distances)) return false;
  if (columns != length) {
    // Both reads succeeded. The broadcast must fail before either effect.
    return !result && result.error() == m::Error::shape_mismatch &&
           result.completed_frontier() == 2 && result.failed_frontier() == 3 &&
           !result.publication_count() && !result.observation_count();
  }
  if (!result || result.publication_count() != 1 || result.observation_count() != 1)
    return false;
  auto snapshot = result.observation(0);
  distances[0] = -2;
  return snapshot.valid() && snapshot.rank() == 1 && snapshot.extent(0) == rows &&
         snapshot.data() && !std::memcmp(snapshot.data(), expected, rows * sizeof(float));
}
} // namespace

int main() {
  if (!check(2, 3, 3) || !check(1, 3, 3) || !check(2, 0, 0) || !check(2, 3, 2))
    return 1;
  std::puts("PASS");
}
