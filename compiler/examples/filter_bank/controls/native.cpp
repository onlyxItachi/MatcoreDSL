#include "native.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <xmmintrin.h>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

namespace {
using Error = m::Error;
struct Failure { Error code; };

// One whole-call scope; no library callback or interposition during arithmetic.
class FloatingPoint {
  std::fenv_t saved;
  unsigned mxcsr;
  unsigned short cw, sw;
  static unsigned short control() {
    unsigned short x;
    asm volatile("fnstcw %0" : "=m"(x));
    return x;
  }
  static unsigned short status() {
    unsigned short x;
    asm volatile("fnstsw %0" : "=am"(x));
    return x;
  }
  void restore() noexcept {
    if (std::fesetenv(&saved) || _mm_getcsr()!=mxcsr || control()!=cw || status()!=sw)
      std::terminate();
  }
public:
  FloatingPoint() {
    if (std::fegetenv(&saved)) throw Failure{Error::unsupported_fp_environment};
    mxcsr=_mm_getcsr();
    cw=control();
    sw=status();
    if (std::fesetenv(FE_DFL_ENV) || (_mm_getcsr() & 0xffc0U)!=0x1f80U ||
        (control() & 0x0c3fU)!=0x003fU) {
      restore();
      throw Failure{Error::unsupported_fp_environment};
    }
  }
  ~FloatingPoint() { restore(); }
};

template<std::size_t R>
Shape count(const std::array<Shape,R> &dims) {
  bool empty=false;
  for (Shape d : dims) {
    if (d>INT64_MAX) throw Failure{Error::extent_overflow};
    empty |= d==0;
  }
  if (empty) return 0;
  Shape size=1;
  for (Shape d : dims) {
    if (d>PTRDIFF_MAX/sizeof(float)/size) throw Failure{Error::extent_overflow};
    size*=d;
  }
  return size;
}

template<class View, std::size_t R>
Shape validate(View view, const std::array<Shape,R> &expected, bool write) {
  static_assert(std::extent_v<decltype(view.extents)> == R);
  const auto dims=std::to_array(view.extents);
  if (!write) {
    count(expected);
    if (dims!=expected) throw Failure{Error::shape_mismatch};
  }
  if (view.access!=m::Access::read_write && view.access!=m::Access::read_only)
    throw Failure{Error::invalid_view};
  const auto size=count(dims);
  if (view.capacity_elements<size) throw Failure{Error::insufficient_capacity};
  if (write && view.access!=m::Access::read_write) throw Failure{Error::access_denied};
  const auto address=reinterpret_cast<std::uintptr_t>(view.data);
  if (size && (!address || address%alignof(float))) throw Failure{Error::invalid_view};
  if (size*sizeof(float)>UINTPTR_MAX-address) throw Failure{Error::extent_overflow};
  if (write && dims!=expected) throw Failure{Error::shape_mismatch};
  return size;
}

template<class View, std::size_t R>
V read_copy(View view, const std::array<Shape,R> &expected) {
  const auto size=validate(view,expected,false);
  return size ? V(view.data,view.data+size) : V{};
}

template<class View, std::size_t R>
void publish(View out, Dims<R> dims, const V &src, Reply &r, Shape site) {
  const Shape n=validate(out,dims,true);
  if (n) std::memmove(out.data,src.data(),n*sizeof(float));
  ++r.publications;
  r.effect=site;
}

// No reassociation: band, channel, column and row sums each start at +0.
void contract(const Call &d, const float *x, const float *a, float *p) {
  const Shape area=d.h*d.w, filters=d.b*d.c;
  for (Shape s=0; s<d.n; ++s)
    for (Shape xy=0; xy<area; ++xy)
      for (Shape f=0; f<filters; ++f) {
        float estimate=0;
        for (Shape l=0; l<d.k; ++l)
          estimate += x[(s*d.k+l)*area+xy] * a[f*d.k+l];
        p[(s*area+xy)*filters+f]=estimate;
      }
}

void score_loss(const Call &d, const float *p, const float *target, float *out) {
  for (Shape s=0; s<d.n; ++s)
    for (Shape j=0; j<d.b; ++j) {
      float total=0;
      for (Shape y=0; y<d.h; ++y) {
        float row=0;
        for (Shape z=0; z<d.w; ++z) {
          float pixel=0;
          for (Shape i=0; i<d.c; ++i) {
            const Shape f=j*d.c+i;
            const float delta=p[((s*d.h+y)*d.w+z)*d.b*d.c+f] - target[f];
            pixel += delta*delta;
          }
          row += pixel;
        }
        total += row;
      }
      out[s*d.b+j]=total;
    }
}
} // namespace

Reply checked(Call d) noexcept {
  Reply r;
  Shape site=1;
  try {
    const auto pred=Dims<5>{d.n,d.h,d.w,d.b,d.c};
    const auto loss=Dims<2>{d.n,d.b};
    V x=read_copy(d.x,std::array{d.n,d.k,d.h,d.w});
    site=2;
    V a=read_copy(d.a,std::array{d.b,d.c,d.taps});
    site=3;
    if (d.taps!=d.k) throw Failure{Error::shape_mismatch};
    V p(count(pred));
    FloatingPoint scope;
    contract(d,x.data(),a.data(),p.data());
    site=4;
    publish(d.predictions,pred,p,r,site);
    site=5;
    r.first=std::make_shared<Snapshot<5>>(pred,read_copy(d.predictions,pred));
    r.effect=site;
    site=6;
    V t=read_copy(d.target,std::array{d.tb,d.tc});
    site=7;
    if (d.tb!=d.b || d.tc!=d.c) throw Failure{Error::shape_mismatch};
    site=10;
    count(std::array{d.n,d.h,d.w,d.b});
    site=11;
    count(std::array{d.n,d.h,d.b});
    site=12;
    V y(count(loss));
    score_loss(d,p.data(),t.data(),y.data());
    site=13;
    publish(d.loss,loss,y,r,site);
    site=14;
    r.last=std::make_shared<Snapshot<2>>(loss,read_copy(d.loss,loss));
    r.effect=site;
    r.completed=15;
    return r;
  } catch (const Failure &e) {
    r.code=e.code;
  } catch (const std::bad_alloc &) {
    r.code=Error::allocation_failure;
  } catch (const std::length_error &) {
    r.code=Error::allocation_failure;
  }
  r.failed=site;
  r.completed=site-1;
  return r;
}

// Sized, disjoint successful workloads only: direct outputs and two copies.
Reply direct(Call d) {
  FloatingPoint scope;
  auto *p=d.predictions.data, *y=d.loss.data;
  contract(d,d.x.data,d.a.data,p);
  auto first=std::make_shared<Snapshot<5>>(Dims<5>{d.n,d.h,d.w,d.b,d.c},
                                           V(p,p+d.n*d.h*d.w*d.b*d.c));
  score_loss(d,p,d.target.data,y);
  auto last=std::make_shared<Snapshot<2>>(Dims<2>{d.n,d.b},V(y,y+d.n*d.b));
  return {Error::ok,0,15,14,2,std::move(first),std::move(last)};
}
