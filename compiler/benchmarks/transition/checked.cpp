// Independent Linux x86-64 control for the right-multiplication recurrence.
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

bool representable(Shape rows, Shape cols) {
  return rows <= INT64_MAX && cols <= INT64_MAX &&
         (!rows || cols <= (PTRDIFF_MAX / sizeof(float)) / rows);
}

Error validate(const Matrix &v, bool write) {
  if (v.access != Access::read_only && v.access != Access::read_write)
    return Error::invalid_view;
  const auto [rows, cols] = v.extents;
  if (!representable(rows, cols))
    return Error::extent_overflow;
  const Shape n = rows * cols;
  if (v.capacity_elements < n)
    return Error::insufficient_capacity;
  if (write && v.access != Access::read_write)
    return Error::access_denied;
  if (!n)
    return Error::ok;
  const auto addr = reinterpret_cast<std::uintptr_t>(v.data);
  if (!addr || addr % alignof(float))
    return Error::invalid_view;
  if (n > (UINTPTR_MAX - addr) / sizeof(float))
    return Error::extent_overflow;
  return Error::ok;
}

Vec snapshot(const Matrix &v) {
  Vec values(v.extents[0] * v.extents[1]);
  if (!values.empty())
    std::memcpy(values.data(), v.data, values.size() * sizeof(float));
  return values;
}

Error read(const Matrix &v, Shape rows, Shape cols, Vec &values) {
  if (!representable(rows, cols))
    return Error::extent_overflow;
  if (v.extents[0] != rows || v.extents[1] != cols)
    return Error::shape_mismatch;
  if (auto e = validate(v, false); e != Error::ok)
    return e;
  values = snapshot(v);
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

Error scopedTransition(const Vec &x, const Vec &a, Vec &y, Vec &scratch,
                       Shape h, Shape k, Shape count) noexcept {
  std::fenv_t saved;
  if (std::fegetenv(&saved))
    return Error::unsupported_fp_environment;
  const auto caller = state();
  auto result = Error::unsupported_fp_environment;
  if (!std::fesetenv(FE_DFL_ENV)) {
    const auto initial = state();
    // Nearest, masked, gradual underflow. Sticky flags may change privately.
    if ((initial.mxcsr & ~63U) == 0x1f80 && (initial.control & 0x0c3f) == 0x003f) {
      if (count && !x.empty())
        directTransition(x.data(), a.data(), y.data(), scratch.data(), h, k, count);
      const auto after = state();
      const bool unchanged = (after.mxcsr & ~63U) == (initial.mxcsr & ~63U) &&
                             after.control == initial.control;
      result = unchanged ? Error::ok : Error::candidate_failure;
    }
  }
  if (std::fesetenv(&saved) || state() != caller)
    std::terminate();
  return result;
}
} // namespace

Checked checkedTransition(Matrix x, Matrix a, Matrix y, Shape h, Shape k,
                          Shape count) noexcept {
  Checked result;
  auto fail = [&](Error error) {
    result.error = error;
    result.failed = result.completed + 1;
    return std::move(result);
  };
  try {
    // Inputs and destination may overlap. Both immutable reads precede
    // the count check, even if no trip or no output element will execute.
    Vec seed, matrix;
    if (auto e = read(x, h, k, seed); e != Error::ok)
      return fail(e);
    result.completed = 1;
    if (auto e = read(a, k, k, matrix); e != Error::ok)
      return fail(e);
    result.completed = 2;

    if (count > INT64_MAX)
      return fail(Error::extent_overflow);
    Vec output(count ? seed.size() : 0);
    Vec scratch(count > 1 && !seed.empty() ? k : 0);
    if (auto e = scopedTransition(seed, matrix, output, scratch, h, k, count);
        e != Error::ok)
      return fail(e);
    result.completed = 3;

    // Unlike read, publish validates the view before comparing shapes.
    if (auto e = validate(y, true); e != Error::ok)
      return fail(e);
    if (y.extents[0] != h || y.extents[1] != k)
      return fail(Error::shape_mismatch);
    const auto &final = count ? output : seed;
    if (!final.empty())
      std::memcpy(y.data, final.data(), final.size() * sizeof(float));
    result.published = true;
    result.completed = result.effect = 4;

    // Failure to allocate this observation does not roll back publication.
    if (auto e = validate(y, false); e != Error::ok)
      return fail(e);
    result.observation = std::make_shared<Snapshot>(snapshot(y), h, k);
    result.completed = result.effect = 5;
    result.completed = 6;
    return result;
  } catch (...) {
    return fail(Error::allocation_failure);
  }
}
