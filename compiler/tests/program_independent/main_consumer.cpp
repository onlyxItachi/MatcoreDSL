#include "api.h"
#include <cstdio>

namespace consumer {
bool inspects(const md::Result &);
}

int main() {
  float a = -2, b = 3, c = 42;
  const md::Storage x{&a, 1, 1, 1}, y{&b, 1, 1, 1}, out{&c, 1, 1, 1, md::Access::read_write};
  auto good = first(x, y, out, 1, 1, 1);
  if (!consumer::inspects(good) || c != -6 || good.observation_count() != 1) return 1;
  auto invalid = x;
  invalid.capacity_elements = 0;
  auto bad = second(invalid, y, out, 1, 1, 1);
  if (consumer::inspects(bad) || bad.failed_frontier() != 1 ||
      bad.publication_count() || c != -6 || !consumer::inspects(good)) return 2;
  std::puts("PASS consumer inspects success and failure");
}
