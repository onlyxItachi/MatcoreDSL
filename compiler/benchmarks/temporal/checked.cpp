// Independent Linux x86-64 C++ control for one fixed rank-four program.
#include "client.h"

#include <algorithm>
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

Error extent(const Shape (&dims)[4], Shape &count) {
  // Check every axis, but a trailing zero makes even a huge prefix empty.
  count = 1;
  for (Shape n : dims) {
    if (n > INT64_MAX)
      return Error::extent_overflow;
    if (!n)
      count = 0;
  }
  if (count)
    for (Shape n : dims) {
      if (n > (PTRDIFF_MAX / sizeof(float)) / count)
        return Error::extent_overflow;
      count *= n;
    }
  return Error::ok;
}

Error validate(const Grid &v, bool write) {
  if (v.access != Access::read_only && v.access != Access::read_write)
    return Error::invalid_view;
  Shape count;
  if (auto e = extent(v.extents, count); e != Error::ok)
    return e;
  if (v.capacity_elements < count)
    return Error::insufficient_capacity;
  if (write && v.access != Access::read_write)
    return Error::access_denied;
  if (!count)
    return Error::ok;
  const auto addr = reinterpret_cast<std::uintptr_t>(v.data);
  if (!addr || addr % alignof(float))
    return Error::invalid_view;
  if (count > (UINTPTR_MAX - addr) / sizeof(float))
    return Error::extent_overflow;
  return Error::ok;
}

struct State {
  unsigned mxcsr;
  unsigned short control, status;
  bool operator==(const State &) const = default;
};

State state() {
  State s{_mm_getcsr(), 0, 0};
  asm volatile("fnstcw %0" : "=m"(s.control));
  asm volatile("fnstsw %0" : "=am"(s.status));
  return s;
}

Error scopedFour(const Vec &x, Vec &y, float offset) noexcept {
  std::fenv_t saved;
  if (std::fegetenv(&saved))
    return Error::unsupported_fp_environment;
  const auto caller = state();
  auto result = Error::unsupported_fp_environment;
  if (!std::fesetenv(FE_DFL_ENV)) {
    const auto initial = state();
    // Nearest, masked, gradual underflow. Sticky flags may change privately.
    if (initial.mxcsr == 0x1f80 && (initial.control & 0x0c3f) == 0x003f) {
      if (!x.empty())
        directFour(x.data(), y.data(), x.size(), offset);
      const auto after = state();
      const bool unchanged = (after.mxcsr & ~63U) == initial.mxcsr &&
                             after.control == initial.control;
      result = unchanged ? Error::ok : Error::candidate_failure;
    }
  }
  if (std::fesetenv(&saved) || state() != caller)
    std::terminate();
  return result;
}

Vec snapshot(const float *data, Shape count) {
  return count ? Vec(data, data + count) : Vec{};
}
} // namespace

Checked checkedFour(Grid x, Grid y, Shape a, Shape b, Shape c, Shape d,
                    float offset) noexcept {
  Checked result;
  auto fail = [&](Error e) {
    result.error = e;
    result.failed = result.completed + 1;
    return std::move(result);
  };
  try {
    const Shape dims[] = {a, b, c, d};
    Shape count;
    if (auto e = extent(dims, count); e != Error::ok)
      return fail(e);
    if (!std::ranges::equal(dims, x.extents))
      return fail(Error::shape_mismatch);
    if (auto e = validate(x, false); e != Error::ok)
      return fail(e);
    const auto seed = snapshot(x.data, count);
    result.completed = 1;

    Vec output(count);
    if (auto e = scopedFour(seed, output, offset); e != Error::ok)
      return fail(e);
    result.completed = 2;

    // Publication validates the destination before comparing shapes. Only
    // private storage is copied into y, even when x and y overlap.
    if (auto e = validate(y, true); e != Error::ok)
      return fail(e);
    if (!std::ranges::equal(dims, y.extents))
      return fail(Error::shape_mismatch);
    if (count)
      std::memcpy(y.data, output.data(), count * sizeof(float));
    result.published = true;
    result.completed = result.effect = 3;

    // An observation failure preserves the publication and its frontier.
    if (auto e = validate(y, false); e != Error::ok)
      return fail(e);
    result.observation =
        std::make_shared<Snapshot>(snapshot(y.data, count), a, b, c, d);
    result.completed = result.effect = 4;
    result.completed = 5;
    return result;
  } catch (...) {
    return fail(Error::allocation_failure);
  }
}
