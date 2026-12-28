#include <matcore/region.h>
#include <vector>

namespace consumer {
#pragma clang attribute push([[noreturn]], apply_to=function(is_member))
struct Result { void report() const; };
#pragma clang attribute pop
template<class T> bool succeeded(const T &result) { return result.ok(); }
bool inspects(const matcore::mdsl::Result &result) {
  return std::vector<bool>{succeeded(result)}.front();
}
} // namespace consumer
