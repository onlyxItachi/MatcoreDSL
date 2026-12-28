// Checked C++ comparison for the fixed corpus, not a replacement SDK.
// The caller supplies dense, live float objects; each axis is at most 128.
#include "client.h"

#include <cfenv>
#include <cstdint>
#include <cstring>
#include <exception>
#include <utility>
#include <xmmintrin.h>

#pragma STDC FENV_ACCESS ON

namespace {
using m::Access;
using m::Error;

Error validate(auto v, Shape count, bool write) {
  if (v.access != Access::read_only && v.access != Access::read_write)
    return Error::invalid_view;
  if (v.capacity_elements < count)
    return Error::insufficient_capacity;
  if (write && v.access != Access::read_write)
    return Error::access_denied;
  if (!count)
    return Error::ok;
  auto addr = reinterpret_cast<std::uintptr_t>(v.data);
  if (!addr || addr % alignof(float))
    return Error::invalid_view;
  if (count > (UINTPTR_MAX - addr) / sizeof(float))
    return Error::extent_overflow;
  return Error::ok;
}

// Install nearest, masked, gradual underflow. Arithmetic may set sticky
// exception flags (low six MXCSR bits), but must not change the controls.
Error scoped(auto operation) {
  std::fenv_t saved;
  if (std::fegetenv(&saved))
    return Error::unsupported_fp_environment;
  auto result = Error::unsupported_fp_environment;
  if (!std::fesetenv(FE_DFL_ENV) && _mm_getcsr() == 0x1f80 &&
      std::fegetround() == FE_TONEAREST) {
    operation(); // Both arithmetic leaves are noexcept.
    result = (_mm_getcsr() & ~63U) == 0x1f80 && std::fegetround() == FE_TONEAREST
                 ? Error::ok
                 : Error::candidate_failure;
  }
  if (std::fesetenv(&saved))
    std::terminate();
  return result;
}

Vec snapshot(const float *data, Shape size) {
  return size ? Vec(data, data + size) : Vec{};
}
} // namespace

Checked checkedChain(Batch x, Batch y, Scores out, Shape b, Shape r, Shape h,
                     Shape d, Shape s) noexcept {
  Checked result;
  auto fail = [&](Error e) {
    result.error = e;
    result.failed = result.completed + 1;
    return std::move(result);
  };
  auto matches = [&](Batch a, Shape rows) {
    return a.extents[0] == b && a.extents[1] == rows &&
           a.extents[2] == h && a.extents[3] == d;
  };
  try {
    // Read snapshots in order, before any potentially overlapping publication.
    if (b > 128 || r > 128 || h > 128 || d > 128)
      return fail(Error::extent_overflow);
    if (!matches(x, r))
      return fail(Error::shape_mismatch);
    const Shape size = b * h * d, n = size * r;
    if (auto e = validate(x, n, false); e != Error::ok)
      return fail(e);
    auto first = snapshot(x.data, n);
    result.completed = 1;

    if (s > 128)
      return fail(Error::extent_overflow);
    if (!matches(y, s))
      return fail(Error::shape_mismatch);
    if (auto e = validate(y, size * s, false); e != Error::ok)
      return fail(e);
    auto second = snapshot(y.data, size * s);
    result.completed = 2;

    // Check the map at 3; materialize squared differences at 4, not p.
    if (r != s)
      return fail(Error::shape_mismatch);
    result.completed = 3;
    Vec q(n);
    auto e = scoped([&] { mapped(first.data(), second.data(), q.data(), n); });
    if (e != Error::ok)
      return fail(e);
    result.completed = 4;

    Vec sum(size, 0.F);
    e = scoped([&] { ordered_sum(q.data(), sum.data(), b, r, h * d); });
    if (e != Error::ok)
      return fail(e);
    result.completed = 5;

    if (out.extents[0] != b || out.extents[1] != h || out.extents[2] != d)
      return fail(Error::shape_mismatch);
    if (auto e = validate(out, size, true); e != Error::ok)
      return fail(e);
    if (size)
      std::memcpy(out.data, sum.data(), size * sizeof(float));
    result.published = true;
    result.completed = result.effect = 6;

    // Failure here must not undo the earlier publication.
    if (auto e = validate(out, size, false); e != Error::ok)
      return fail(e);
    result.observation = std::make_shared<Snapshot>(snapshot(out.data, size), b, h, d);
    result.completed = result.effect = 7;
    result.completed = 8;
    return result;
  } catch (...) {
    return fail(Error::allocation_failure);
  }
}
