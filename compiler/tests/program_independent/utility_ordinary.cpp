// Ordinary C++ linkage around includes does not change ownership. Names
// in nested namespaces must not redirect the installed header's types.
namespace matcore::mdsl { namespace mdslc {} namespace std {} }
namespace matcore::mdslc::runtime::closed_host_v1::std {}
extern "C++" {
#include <matcore/detail/region_storage.h>
}
#include <matcore/region.h>
static_assert(::std::is_same_v<matcore::mdsl::Access,
              matcore::mdslc::runtime::closed_host_v1::Access>);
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
