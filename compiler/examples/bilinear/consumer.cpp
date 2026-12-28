#include "client.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <immintrin.h>
#include <string_view>

#pragma STDC FENV_ACCESS ON

namespace {
using SV = std::string_view;
constexpr float sentinel = -913719.F;
constexpr auto write = m::Access::read_write;

char current = '?';
unsigned cases = 0;
#define REQUIRE(expr) do { if (!(expr)) { \
  std::fprintf(stderr,"arm %c case %u line %d: %s\n",current,cases,__LINE__,#expr); \
  std::exit(1); } } while (false)

struct State {
  unsigned mxcsr;
  unsigned short cw, sw;
  bool operator==(const State &) const = default;
};

State state() {
  State s{_mm_getcsr(), 0, 0};
  asm volatile("fnstcw %0" : "=m"(s.cw));
  asm volatile("fnstsw %0" : "=am"(s.sw));
  return s;
}

void resetFP() {
  REQUIRE(std::fesetenv(FE_DFL_ENV) == 0);
  REQUIRE(std::fegetround() == FE_TONEAREST && state().mxcsr == 0x1f80);
}

void owners(char **args) {
  namespace fs = std::filesystem;
  void *addresses[2]{};
  for (int index=0; index<2; ++index) {
    auto symbol = args[index*2], expected = args[index*2+1];
    Dl_info info{};
    auto address = addresses[index] = dlsym(RTLD_DEFAULT,symbol);
    const auto entry = index==0 ? sdkBilinearH : sdkBilinearP;
    REQUIRE(address==reinterpret_cast<void *>(entry));
    REQUIRE(address && dladdr(address,&info) && info.dli_fname && info.dli_sname);
    REQUIRE(SV(info.dli_sname) == symbol && fs::canonical(info.dli_fname)==expected);
  }
  REQUIRE(addresses[0]!=addresses[1]);
}

// FNV-1a-64 over binary32 bytes, least significant first (including signed zero).
unsigned long long checksum(const float *values, std::size_t count) {
  static_assert(sizeof(unsigned long long) == 8);
  unsigned long long hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < count; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(values[i]);
    for (unsigned shift = 0; shift < 32; shift += 8)
      hash = (hash ^ ((bits >> shift) & 0xffu)) * 1099511628211ULL;
  }
  return hash;
}

void same(const float *got, const Vec &expected) {
  if (!expected.empty()) REQUIRE(got && !std::memcmp(got,expected.data(),expected.size()*sizeof(float)));
}

struct Cell {
  Shape rows, k;
  Vec a, x, v, oldA, oldX, oldV, reference, y, work, out;

  Cell(Shape rows, Shape k, Vec matrix = {}, Vec right = {}, Vec left = {})
      : rows(rows), k(k), a(matrix), x(right), v(left), y(rows), work(rows+2), out(3) {
    REQUIRE(rows<=769 && k<=769);
    const bool exact = a.empty() && rows && k;
    if (exact) {
      REQUIRE(rows%2 && k%2 && 125*rows*k < (1<<24));
      std::uint32_t seed = 0xbe171202;
      auto fill = [&](Vec &values, Shape n) {
        values.resize(n);
        for (auto &value : values) {
          seed = seed*1664525u + 1013904223u;
          value = (2*int((seed>>16)%6)-5)/8.F;
        }
        REQUIRE(*std::min_element(values.begin(),values.end()) <
                *std::max_element(values.begin(),values.end()));
      };
      fill(a,rows*k);
      fill(x,k);
      fill(v,rows);
    }
    REQUIRE(a.size()==rows*k && x.size()==k && v.size()==rows);
    oldA = a;
    oldX = x;
    oldV = v;
    // Round each multiply, then each add, separately to f32.
    float score = 0;
    std::int64_t scaledScore = 0;
    for (Shape i=0; i<rows; ++i) {
      std::int64_t scaled = 0;
      for (Shape j=0; j<k; ++j) {
        const auto u = a[i*k+j], z = x[j];
        y[i] = float(double(y[i]) + float(double(u)*z));
        if (exact) scaled += int(8*u)*int(8*z);
      }
      if (exact) {
        REQUIRE(scaled != 0 && y[i]==float(scaled)/64.F);
        scaledScore += int(8*v[i])*scaled;
      }
      score = float(double(score) + float(double(v[i])*y[i]));
    }
    if (exact) REQUIRE(scaledScore != 0 && score == float(scaledScore)/512.F);
    reference = {score};
  }
};

enum Case { regular, overA, overX, overV, shortA, shortX, badGemv,
            shortV, badDot, shortOut, deniedOut };

template<char arm>
void check(Cell &c, Case mode=regular) {
  current = arm;
  ++cases;
  constexpr bool sdk = arm=='H' || arm=='P', checked = arm=='C';
  const bool alias = mode>=overA && mode<=overV;
  const Shape fail = mode==shortA ? 1 : mode==shortX ? 2 : mode==badGemv ? 3 :
                     mode==shortV ? 4 : mode==badDot ? 5 :
                     mode==shortOut || mode==deniedOut ? 6 : 0;
  const auto error = mode==badGemv || mode==badDot ? m::Error::shape_mismatch :
                     mode==deniedOut ? m::Error::access_denied :
                     fail ? m::Error::insufficient_capacity : m::Error::ok;
  REQUIRE(sdk || checked || mode==regular);
  const Shape rows = c.rows, k = c.k, n = k-(mode==badGemv), p = rows-(mode==badDot);
  REQUIRE(mode==regular || (rows>1 && k>1));
  std::fill(c.out.begin(),c.out.end(),sentinel);
  std::fill(c.work.begin(),c.work.end(),sentinel);
  float *dst = mode==overA ? c.a.data()+1 : mode==overX ? c.x.data()+1 :
               mode==overV ? c.v.data()+1 : c.out.data()+1;
  auto *y = c.work.data()+1;
  // Also invalidate later descriptors to check which failure wins.
  Matrix a{c.a.data(),{rows,k},rows*k-(mode==shortA)};
  Vector x{c.x.data(),{n},n-bool(fail && fail<=2)};
  Vector v{c.v.data(),{p},p-bool(fail && fail<=4)};
  Scalar s{dst,1ULL-bool(fail && mode!=deniedOut),
           mode==deniedOut ? m::Access::read_only : write};
  m::Observation observed;
  Snapshot retained;
  resetFP();
  if constexpr (sdk || checked) {
    REQUIRE(std::fesetround(FE_UPWARD)==0 && std::feraiseexcept(FE_DIVBYZERO)==0);
    _mm_setcsr(_mm_getcsr() | 0x8040u);
    REQUIRE((_mm_getcsr() & 0x8040u)==0x8040u && std::fegetround()==FE_UPWARD && std::fetestexcept(FE_DIVBYZERO));
  }
  const auto saved = state();
  if constexpr (sdk) {
    constexpr auto entry = arm=='H' ? sdkBilinearH : sdkBilinearP;
    auto r = entry(a,x,v,s,rows,k,n,p);
    REQUIRE(r.ok()==!fail && r.error()==error && r.failed_frontier()==fail);
    REQUIRE(r.completed_frontier()==(fail ? fail-1 : 8));
    REQUIRE(r.completed_effect_frontier()==(fail ? 0 : 7));
    REQUIRE(r.publication_count()==!fail && r.observation_count()==!fail);
    if (fail) {
      auto loc = r.failure_location();
      REQUIRE(loc.file && SV(loc.file).ends_with(arm=='H' ? "bilinearH.mdsl" : "bilinearP.mdsl") &&
              loc.line==4+fail && loc.column);
    }
    observed = r.observation(0);
    REQUIRE(observed.valid()==!fail);
  } else if constexpr (checked) {
    auto r = checkedBilinear(a,x,v,s,rows,k,n,p);
    REQUIRE(r.error==error && r.failed==fail && r.completed==(fail ? fail-1 : 8));
    REQUIRE(r.effect==(fail ? 0 : 7) && r.published==!fail && bool(r.observation)==!fail);
    retained = r.observation;
  } else {
    static_assert(arm=='D');
    direct_gemv(a.data,x.data,y,rows,k);
    *dst = direct_dot(v.data,y,rows);
  }
  if constexpr (sdk || checked) REQUIRE(state()==saved);
  else REQUIRE((state().mxcsr & ~63U)==0x1f80 && std::fegetround()==FE_TONEAREST);
  resetFP();
  auto checkInput = [&](Vec &values, const Vec &old, Case which) {
    if (mode==which) {
      auto modified = old;
      modified[1] = c.reference[0];
      same(values.data(),modified);
    } else same(values.data(),old);
  };
  checkInput(c.a,c.oldA,overA);
  checkInput(c.x,c.oldX,overX);
  checkInput(c.v,c.oldV,overV);
  REQUIRE(c.work.front()==sentinel && c.work.back()==sentinel);
  if constexpr (!(sdk || checked)) same(y,c.y);
  REQUIRE(c.out.front()==sentinel && c.out.back()==sentinel);
  if (fail || alias)
    REQUIRE(std::all_of(c.out.begin(),c.out.end(),[](float v) {return v==sentinel;}));
  if (!fail) {
    same(dst,c.reference);
    std::fill_n(dst,1,sentinel);
    if constexpr (sdk) {
      REQUIRE(observed.valid() && observed.rank()==0);
      same(observed.data(), c.reference);
    }
    if constexpr (checked) {
      REQUIRE(retained && retained->size()==1);
      same(retained->data(), c.reference);
    }
  }
  if (alias) {
    c.a = c.oldA;
    c.x = c.oldX;
    c.v = c.oldV;
  }
}

void disjoint(Cell &c) {
  check<'H'>(c);
  check<'P'>(c);
  check<'C'>(c);
  check<'D'>(c);
}

void controls() {
  Cell emptyRows(0,3,{},{1.F,2.F,3.F},{});
  Cell emptyK(3,0,{},{},{1.F,2.F,3.F});
  Cell zero(1,1,{-0.F},{1.F},{-1.F});
  Cell tinyGemv(1,1,{0x1p-149F},{1.F},{1.F});
  Cell tinyDot(1,1,{1.F},{1.F},{0x1p-149F});
  Cell orderGemv(1,3,{0x1p27F,-0x1p27F,1.F},{1.F,1.F,1.F},{1.F});
  Cell orderDot(3,1,{1.F,1.F,1.F},{1.F},{0x1p27F,-0x1p27F,1.F});
  Cell contractGemv(1,2,{-1.F,1+0x1p-23F},{1.F,1-0x1p-23F},{1.F});
  Cell contractDot(2,1,{1.F,1-0x1p-23F},{1.F},{-1.F,1+0x1p-23F});

  // Eight terms: each +1 rounds away; grouping the ones can change the sum.
  const Vec big{0x1p24F,1,1,1,1,1,1,1}, ones(8,1);
  Cell longOrderGemv(1,8,big,ones,{1});
  Cell longOrderDot(8,1,ones,{1},big);
  // Final product rounds to 1 before adding -1. A fused step gives -2^-46.
  const Vec lhs{1,-1,2,-2,3,-3,-1,1+0x1p-23F}, rhs{1,1,1,1,1,1,1,1-0x1p-23F};
  Cell longContractGemv(1,8,lhs,rhs,{1});
  Cell longContractDot(8,1,rhs,{1},lhs);
  for (Cell *c : {&longOrderGemv,&longOrderDot}) REQUIRE(c->reference[0]==0x1p24F);
  for (Cell *c : {&longContractGemv,&longContractDot}) REQUIRE(c->reference[0]==0.F);
  for (Cell *c : {&emptyRows,&emptyK,&zero,&tinyGemv,&tinyDot,&orderGemv,&orderDot,
                  &contractGemv,&contractDot,&longOrderGemv,&longOrderDot,
                  &longContractGemv,&longContractDot})
    disjoint(*c);
}

void study(const char *name, Shape rows, Shape k, int numerator, unsigned long long hash) {
  Cell c(rows,k);
  // Independent column-order integer oracle: (v^T A)x, scaled by 8^3.
  std::int64_t scaled = 0;
  for (Shape j=0; j<k; ++j) {
    std::int64_t column = 0;
    for (Shape i=0; i<rows; ++i) column += int(8*c.v[i])*int(8*c.a[i*k+j]);
    scaled += column*int(8*c.x[j]);
  }
  REQUIRE(scaled==numerator && c.reference[0]==float(numerator)/512.F);
  REQUIRE(checksum(c.reference.data(),1)==hash);
  std::printf("ORACLE,%s,%016llx\n",name,hash);
  disjoint(c);
  for (Case mode : {overA,overX,overV,shortA,shortX,badGemv,shortV,badDot,shortOut,deniedOut}) {
    check<'H'>(c,mode);
    check<'P'>(c,mode);
    check<'C'>(c,mode);
  }
}
} // namespace

int main(int argc, char **argv) {
  REQUIRE(argc==5);
  owners(argv+1);
  resetFP();
  // Require FTZ and DAZ before setting them (MXCSR_MASK at byte 28).
  alignas(16) unsigned char fx[512];
  _fxsave(fx);
  unsigned mask;
  std::memcpy(&mask,fx+28,sizeof(mask));
  REQUIRE((mask & 0x8040U)==0x8040U);
  controls();
  study("small-19x43",19,43,-1451,0x3887f87f0149f9b8ULL);
  study("wide-127x769",127,769,-19823,0xca0b8e7b5c839eebULL);
  study("tall-769x127",769,127,17841,0x26b3e07ef70c47b2ULL);
  owners(argv+1);
  REQUIRE(cases==154);
  std::printf("PASS: %u bilinear checks (H P C D)\n",cases);
}
