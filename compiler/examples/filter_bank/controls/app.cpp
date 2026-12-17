#include "scoreH.h"
#include "scoreR.h"
#include "scoreF.h"
#include "scoreC.h"
#include "native.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string_view>
#include <utility>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

namespace {
using Error = m::Error;
char current='?';
const char *phase="setup";
unsigned cases=0;
#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr,"%s arm %c case %u line %d: %s\n",phase,current,cases,__LINE__,#x); \
  std::exit(1); \
} } while (false)

struct FP {
  unsigned mxcsr;
  unsigned short cw, sw;
  bool operator==(const FP &) const = default;
};
FP fp() {
  FP f{_mm_getcsr(),0,0};
  asm volatile("fnstcw %0" : "=m"(f.cw));
  asm volatile("fnstsw %0" : "=am"(f.sw));
  return f;
}
void resetFP() {
  CHECK(std::fesetenv(FE_DFL_ENV)==0);
  const auto state=fp();
  CHECK((state.cw & 0x0c3fU)==0x003fU && state.mxcsr==0x1f80U);
  CHECK(std::fegetround()==FE_TONEAREST && std::fetestexcept(FE_ALL_EXCEPT)==0);
}

using Size = Shape;
struct Copies { V predictions,loss; };
// Independent oracle: scatter by input index, round after each operation,
// then collapse dense flat buffers by successively selected axis strides.
static V collapse(const V &in, Size extent, Size stride) {
  V out(in.size()/extent);
  for (Size i=0; i<in.size(); ++i) {
    auto &acc=out[i/(stride*extent)*stride+i%stride];
    acc=float(double(acc)+double(in[i]));
  }
  return out;
}
struct Inputs { V x, a, t; };
static Copies oracle(Dims<6> d, const Inputs &in, bool overlap) {
  auto [n,k,h,w,b,c]=d;
  V pred(n*h*w*b*c);
  for (Size i=0; i<in.x.size(); ++i) {
    const Size band=i/(h*w)%k, pixel=i/(k*h*w)*(h*w)+i%(h*w);
    for (Size f=0; f<b*c; ++f) {
      const float term=float(double(in.x[i])*double(in.a[f*k+band]));
      auto &acc=pred[pixel*b*c+f];
      acc=float(double(acc)+double(term));
    }
  }
  V square(pred.size());
  for (Size i=0; i<pred.size(); ++i) {
    const float sub=float(double(pred[i])-double((overlap ? pred : in.t)[i%(b*c)]));
    square[i]=float(double(sub)*double(sub));
  }
  return {pred,collapse(collapse(collapse(square,c,1),w,b),h,b)};
}
static void same(const float *actual, const V &expected) {
  CHECK(actual && !std::memcmp(actual,expected.data(),expected.size()*sizeof(float)));
}
static constexpr float guard=-1234567.F;
struct Cell {
  const char *name;
  Dims<6> d;
  Inputs in, frozen;
  Copies ref, alias;
  V p,y;
  Cell(const char *label, Dims<6> dims) : name(label),d(dims) {
    auto [n,k,h,w,b,c]=d;
    in={V(n*k*h*w),V(b*c*k),V(b*c)};
    unsigned state=20261216;
    for (auto *data:{&in.x,&in.a,&in.t})
      for (float &v:*data) {
        state=state*1664525U+1013904223U;
        v=float(int(state>>20)-2048)/997.F;
      }
    frozen=in;
    ref=oracle(d,frozen,false);
    alias=oracle(d,frozen,true);
    CHECK(ref.loss!=alias.loss);
    p.resize(ref.predictions.size()+2);
    y.resize(ref.loss.size()+2);
  }
};

enum Mode { normal, overlap, crossed, wrongInput, badTaps, readOnly, shortTarget, swapped, shortLoss };
struct Case { Mode mode; Shape fail; Error error; };
constexpr Case success{normal,0,Error::ok};
constexpr Case controls[]{
  success, {overlap,0,Error::ok}, {crossed,0,Error::ok},
  {wrongInput,1,Error::shape_mismatch}, {badTaps,3,Error::shape_mismatch},
  {readOnly,4,Error::access_denied}, {shortTarget,6,Error::insufficient_capacity},
  {swapped,7,Error::shape_mismatch}, {shortLoss,13,Error::insufficient_capacity}
};

Call prepare(Cell &t, Case test) {
  const auto [n,k,h,w,b,c]=t.d;
  auto &[x,a,target]=t.in;
  std::fill(t.p.begin(),t.p.end(),guard);
  std::fill(t.y.begin(),t.y.end(),guard);
  auto *p=t.p.data()+1, *y=t.y.data()+1;
  const Mode mode=test.mode;
  const bool overwrite=mode==crossed;
  const bool alias=overwrite || mode==overlap;
  if (overwrite) {
    CHECK(a.size()<=t.ref.predictions.size());
    std::copy(a.begin(),a.end(),p);
  }
  const Shape taps=k-(mode==badTaps), tb=mode==swapped ? c : b, tc=mode==swapped ? b : c;
  constexpr auto rw=m::Access::read_write;
  return {{x.data(),{n,k,h+(mode==wrongInput),w},x.size()},
          {overwrite ? p : a.data(),{b,c,taps},a.size()},
          {alias ? p : target.data(),{tb,tc},target.size()-(mode==shortTarget)},
          {p,{n,h,w,b,c},t.ref.predictions.size(),mode==readOnly ? m::Access::read_only : rw},
          {overwrite ? p : y,{n,b},n*b-(test.fail!=0),rw},
          n,k,h,w,b,c,taps,tb,tc};
}

void unchanged(const V &data) {
  for (float x : data) CHECK(x==guard);
}
template<std::size_t R>
void snapshot(const m::Observation &o, Dims<R> dims, const V &expected) {
  CHECK(o.valid() && o.rank()==dims.size());
  for (Shape j=0; j<dims.size(); ++j) CHECK(o.extent(j)==dims[j]);
  same(o.data(),expected);
}
template<std::size_t R>
void snapshot(const Owner<R> &o, Dims<R> dims, const V &expected) {
  CHECK(o && o->dims==dims && o->values.size()==expected.size());
  same(o->values.data(),expected);
}

// FNV-1a-64, predictions then loss, each f32 low byte first.
using Hash = unsigned long long;
Hash checksum(const float *p, Size pn, const float *y, Size yn) {
  static_assert(sizeof(Hash)==8);
  Hash hash=14695981039346656037ULL;
  auto fold=[&](const float *buffer, Size size) {
    for (Size i=0; i<size; ++i) {
      const auto bits=std::bit_cast<std::uint32_t>(buffer[i]);
      for (unsigned shift=0; shift<32; shift+=8)
        hash=(hash^((bits>>shift)&255u))*1099511628211ULL;
    }
  };
  fold(p,pn);
  fold(y,yn);
  return hash;
}

template<char arm>
void check(Cell &cell, Case test) {
  current=arm;
  ++cases;
  constexpr bool native=arm=='N' || arm=='D';
  const Call c=prepare(cell,test);
  const Shape effects=test.fail==0 ? 2 : test.fail>5 ? 1 : 0;
  const Shape completed=test.fail ? test.fail-1 : 15;
  const Shape effect=effects==2 ? 14 : effects ? 5 : 0;
  m::Observation first,last;
  Owner<5> a;
  Owner<2> z;
  const auto saved=fp();
  // Retain only the observations past destruction of the reply.
  {
    if constexpr (native) {
      auto r=arm=='D' ? checked(c) : direct(c);
      CHECK(r.code==test.error && r.failed==test.fail && r.completed==completed);
      CHECK(r.effect==effect && r.publications==effects);
      CHECK(bool(r.first)==(effects>=1) && bool(r.last)==(effects==2));
      a=std::move(r.first);
      z=std::move(r.last);
    } else {
      constexpr auto run=arm=='H' ? scoreH : arm=='R' ? scoreR : arm=='C' ? scoreC : scoreF;
      auto r=run(c.x,c.a,c.target,c.predictions,c.loss,
                 c.n,c.k,c.h,c.w,c.b,c.c,c.taps,c.tb,c.tc);
      CHECK(r.ok()==!test.fail && r.error()==test.error);
      CHECK(r.failed_frontier()==test.fail && r.completed_frontier()==completed);
      CHECK(r.completed_effect_frontier()==effect && r.publication_count()==effects &&
            r.observation_count()==effects);
      if (test.fail) {
        auto loc=r.failure_location();
        const char suffix[]{'s','c','o','r','e',arm,'.','m','d','s','l',0};
        CHECK(loc.file && std::string_view(loc.file).ends_with(suffix) &&
              loc.line==test.fail+6 && loc.column);
      }
      first=r.observation(0);
      last=r.observation(1);
    }
  }
  CHECK(fp()==saved);

  same(cell.in.x.data(),cell.frozen.x);
  same(cell.in.a.data(),cell.frozen.a);
  same(cell.in.t.data(),cell.frozen.t);
  CHECK(cell.p.front()==guard && cell.p.back()==guard &&
        cell.y.front()==guard && cell.y.back()==guard);
  const bool overwrite=test.mode==crossed;
  const auto &p=cell.ref.predictions;
  const auto &y=(overwrite || test.mode==overlap) ? cell.alias.loss : cell.ref.loss;
  if (overwrite) {
    CHECK(y.size()<p.size());
    same(c.loss.data,y);
    CHECK(!std::memcmp(c.predictions.data+y.size(),p.data()+y.size(),
                       (p.size()-y.size())*sizeof(float)));
  } else if (effects) same(c.predictions.data,p);
  else unchanged(cell.p);
  if (effects==2 && !overwrite) same(c.loss.data,y);
  else unchanged(cell.y);
  std::fill(cell.p.begin(),cell.p.end(),-11.F);
  std::fill(cell.y.begin(),cell.y.end(),-22.F);
  const Dims<5> pd{c.n,c.h,c.w,c.b,c.c};
  const Dims<2> yd{c.n,c.b};
  if constexpr (native) {
    if (effects) snapshot(a,pd,p);
    if (effects==2) snapshot(z,yd,y);
  } else {
    CHECK(first.valid()==(effects>=1) && last.valid()==(effects==2));
    if (effects) snapshot(first,pd,p);
    if (effects==2) snapshot(last,yd,y);
  }
}

template<char arm>
void suite(Cell &cell) {
  for (auto test : controls) check<arm>(cell,test);
}

void test(Cell &cell, Hash expected) {
  phase=cell.name;
  current='?';
  resetFP();
  const auto &[p,y]=cell.ref;
  const auto hash=checksum(p.data(),p.size(),y.data(),y.size());
  CHECK(hash==expected);
  std::printf("ORACLE,%s,%016llx\n",cell.name,hash);

  // Deliberately nondefault caller state: rounding, sticky flag, FTZ and DAZ.
  CHECK(std::fesetround(FE_UPWARD)==0 && std::feraiseexcept(FE_DIVBYZERO)==0);
  _mm_setcsr(_mm_getcsr() | 0x8040U);
  CHECK(std::fegetround()==FE_UPWARD && std::fetestexcept(FE_DIVBYZERO));
  suite<'H'>(cell);
  suite<'R'>(cell);
  suite<'C'>(cell);
  suite<'F'>(cell);
  check<'N'>(cell,success); // The direct loops require valid disjoint storage.
  suite<'D'>(cell);
  resetFP();
}
} // namespace

int main() {
  resetFP();
  // Refuse to set a reserved DAZ bit. FXSAVE reports MXCSR_MASK at byte 28.
  alignas(16) unsigned char state[512];
  _fxsave(state);
  unsigned mask;
  std::memcpy(&mask,state+28,sizeof(mask));
  CHECK((mask & 0x8040U)==0x8040U);

  Cell small("small",{2,5,3,4,3,2}), large("large",{2,8,24,32,8,6});
  test(small,0x62ec0a92a38d086fULL);
  test(large,0xc370b0617575c1c3ULL);
  CHECK(cases==92);
  std::printf("PASS: %u filter-bank checks (H R C F N D)\n",cases);
}
