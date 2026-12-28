#include "client.h"
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <exception>
#include <xmmintrin.h>

#pragma STDC FENV_ACCESS ON

namespace {
using m::Error;
using m::Access;

Error validate(auto v, Shape count, bool write) {
  if (v.access != Access::read_only && v.access != Access::read_write) return Error::invalid_view;
  if (v.capacity_elements < count) return Error::insufficient_capacity;
  if (write && v.access != Access::read_write) return Error::access_denied;
  if (!count) return Error::ok;
  auto addr = reinterpret_cast<std::uintptr_t>(v.data);
  if (!addr || addr % alignof(float)) return Error::invalid_view;
  if (count > (UINTPTR_MAX - addr)/sizeof(float)) return Error::extent_overflow;
  return Error::ok;
}

Error scoped(auto operation) {
  std::fenv_t saved;
  if (std::fegetenv(&saved)) return Error::unsupported_fp_environment;
  auto result = Error::unsupported_fp_environment;
  if (!std::fesetenv(FE_DFL_ENV) && _mm_getcsr()==0x1f80 && std::fegetround()==FE_TONEAREST) {
    operation(); // arithmetic functions are noexcept
    result = (_mm_getcsr() & ~63U)==0x1f80 && std::fegetround()==FE_TONEAREST
               ? Error::ok : Error::candidate_failure;
  }
  if (std::fesetenv(&saved)) std::terminate();
  return result;
}

Vec snapshot(const float *data, Shape size) {
  return size ? Vec(data, data+size) : Vec{};
}
} // namespace

// Restricted control: live contiguous objects, every logical axis <= 769.
Checked checkedBilinear(Matrix a, Vector x, Vector v, Scalar out,
                        Shape rows, Shape k, Shape n, Shape p) noexcept {
  Checked r;
  auto fail = [&](Error e) {
    r.error = e;
    r.failed = r.completed + 1;
    return std::move(r);
  };
  try {
    if (rows > 769 || k > 769) return fail(Error::extent_overflow);
    if (a.extents[0]!=rows || a.extents[1]!=k) return fail(Error::shape_mismatch);
    if (auto e = validate(a,rows*k,false); e!=Error::ok) return fail(e);
    auto first = snapshot(a.data,rows*k);
    r.completed = 1;

    if (n > 769) return fail(Error::extent_overflow);
    if (x.extents[0]!=n) return fail(Error::shape_mismatch);
    if (auto e = validate(x,n,false); e!=Error::ok) return fail(e);
    auto second = snapshot(x.data,n);
    r.completed = 2;

    if (n!=k) return fail(Error::shape_mismatch);
    Vec y(rows);
    auto e = scoped([&] { direct_gemv(first.data(),second.data(),y.data(),rows,k); });
    if (e!=Error::ok) return fail(e);
    r.completed = 3;

    if (p > 769) return fail(Error::extent_overflow);
    if (v.extents[0]!=p) return fail(Error::shape_mismatch);
    if (auto e = validate(v,p,false); e!=Error::ok) return fail(e);
    auto third = snapshot(v.data,p);
    r.completed = 4;

    if (p!=rows) return fail(Error::shape_mismatch);
    float score;
    e = scoped([&] { score = direct_dot(third.data(),y.data(),rows); });
    if (e!=Error::ok) return fail(e);
    r.completed = 5;

    if (auto e = validate(out,1,true); e!=Error::ok) return fail(e);
    std::memcpy(out.data,&score,sizeof(float));
    r.published = true;
    r.completed = r.effect = 6;
    if (auto e = validate(out,1,false); e!=Error::ok) return fail(e);
    r.observation = std::make_shared<Vec>(out.data,out.data+1);
    r.completed = r.effect = 7;
    r.completed = 8;
    return r;
  } catch (...) { return fail(Error::allocation_failure); }
}
