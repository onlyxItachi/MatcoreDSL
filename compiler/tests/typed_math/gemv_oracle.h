// Consumer-side oracle, appended after the authenticated region. This code is
// ordinary C++: its row/column indexing and ordered arithmetic do not call MDSLC.
#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using F = std::vector<float>;
using md::Shape;
static void check(bool good, const char *what) {
  if (!good) { std::fprintf(stderr, "GEMV oracle: %s\n", what); std::abort(); }
}
// The executable fixture targets glibc on Linux x86-64. Snapshot the x87 and
// SSE fields via libc so the frozen host needs no instruction-level assembly.
struct OracleFpSnapshot {
  unsigned short control, status;
  unsigned mxcsr;
  bool operator==(const OracleFpSnapshot &) const = default;
};
static std::fenv_t oracleFpEnvironment() {
  std::fenv_t env{};
  check(std::fegetenv(&env)==0,"read caller FP environment");
  return env;
}
static OracleFpSnapshot oracleFpSnapshot() {
  const auto env=oracleFpEnvironment();
  return {env.__control_word,env.__status_word,env.__mxcsr};
}
static void oracleEnableFlush() {
  auto env=oracleFpEnvironment();
  env.__mxcsr |= 0x8040U; // FTZ | DAZ
  check(std::fesetenv(&env)==0,"enable caller FTZ and DAZ");
}
static bool same(float a, float b) {
  return std::isnan(a) ? std::isnan(b) : std::bit_cast<unsigned>(a) == std::bit_cast<unsigned>(b);
}
static float step(float sum, float a, float b) {
  volatile float product = a * b;
  volatile float added = sum + product;
  return added;
}
static F mv(const F &a, Shape m, Shape k, const F &x, bool transpose) {
  F y(transpose ? k : m, 0.0F);
  for (Shape i = 0; i < y.size(); ++i)
    for (Shape j = 0; j < (transpose ? m : k); ++j)
      y[i] = step(y[i], a[transpose ? j*k+i : i*k+j], x[j]);
  return y;
}
static F mm(const F &a, const F &b, Shape m, Shape k, Shape n) {
  F c(m*n, 0.0F);
  for (Shape i=0; i<m; ++i) for (Shape j=0; j<n; ++j)
    for (Shape h=0; h<k; ++h) c[i*n+j] = step(c[i*n+j],a[i*k+h],b[h*n+j]);
  return c;
}
static void match(const float *p, const F &expected) {
  for (Shape i=0; i<expected.size(); ++i) check(same(expected[i],p[i]),"strict numerical mismatch");
}
static void owning(const md::Observation &o, const F &expected) {
  check(o.valid() && o.rank()==1 && o.extent(0)==expected.size() && o.extent(1)==0 &&
        o.rows()==0 && o.columns()==0,"ranked owning observation");
  match(o.data(),expected);
}
static V view(float *p, Shape extent, Shape cap) {
  return {p, {extent}, cap, md::Access::read_write};
}
static unsigned count;
static void run(Shape m, Shape k, Shape n, F a, F b, F x, int fault=0) {
  ++count;
  const Shape out = mode==0 ? m : mode==1 ? k : n;
  F output(out+2,-787.0F), shared(m+2,7.0F);
  const Shape inner=mode==0 ? k : mode==1 ? m : n;
  F prefix, expected;
  if (fault!=1) {
    if (mode==2) {
      const F c=mm(a,b,m,k,n);
      prefix=mv(c,m,n,x,false);
      // Late starts one element after Prefix: all but the last element are
      // bytes from the just-completed publication, the last is still seven.
      F late(m,7.0F); for(Shape i=0; i+1<m; ++i) late[i]=prefix[i+1];
      expected=mv(c,m,n,late,true);
    } else expected=mv(a,m,k,x,mode==1);
  }
  auto A=md::Storage{a.data(),m,k,a.size(),md::Access::read_only};
  auto B=md::Storage{b.data(),k,n,b.size(),md::Access::read_only};
  if (mode!=2) B={nullptr,0,0,0,md::Access::read_only};
  auto X=view(x.data(),fault==1 ? x.size() : inner,x.size());
  auto P=view(shared.data(),m,m), L=view(shared.data()+1,m,fault==2 ? 0 : m);
  auto Y=view(output.data()+1,out,out);
  std::fenv_t saved;
  check(std::fegetenv(&saved)==0 && std::fesetround(FE_DOWNWARD)==0,"prepare caller rounding");
  check(std::feraiseexcept(FE_INEXACT)==0,"raise caller inexact flag");
  oracleEnableFlush();
  const auto before=oracleFpSnapshot();
  auto result=pipeline(A,B,X,P,L,Y,m,k,n,X.extents[0]);
  const bool restored=oracleFpSnapshot()==before;
  check(std::fesetenv(&saved)==0 && restored,"caller FP state not exactly restored");
  check(output.front()==-787 && output.back()==-787 && shared.back()==7,"guard elements retained");
  if (fault) {
    const unsigned f=fault==2 ? 8 : mode==2 ? 5 : 3;
    check(!result.ok() && result.error()==(fault==2 ? md::Error::insufficient_capacity : md::Error::shape_mismatch) &&
          result.failed_frontier()==f && result.completed_frontier()==f-1 &&
          result.completed_effect_frontier()==(fault==2 ? 7u : 0u) &&
          result.publication_count()==(fault==2 ? 1u : 0u) &&
          result.observation_count()==(fault==2 ? 1u : 0u) && result.failure_location().file &&
          result.failure_location().line==(fault==2 ? late_line : product_line),"wrong failure prefix/location");
    check(std::all_of(output.begin(),output.end(),[](float e){return e==-787;}),"late write after failure");
  } else {
    check(result.ok() && result.completed_frontier()==(mode==2 ? 12u : 6u) &&
          result.completed_effect_frontier()==(mode==2 ? 11u : 5u) &&
          result.publication_count()==(mode==2 ? 2u : 1u) &&
          result.observation_count()==result.publication_count(),"wrong successful trace");
    match(output.data()+1,expected);
  }
  if (mode==2 && fault!=1) {
    match(shared.data(),prefix); auto obs=result.observation(0);
    std::fill(shared.begin(),shared.end(),-99); owning(obs,prefix);
  }
  if (!fault) {
    auto obs=result.observation(mode==2?1:0); std::fill(output.begin(),output.end(),-99);
    owning(obs,expected);
  }
}
int main() {
  check(std::fesetenv(FE_DFL_ENV)==0,"oracle RNE environment");
  if (mode==2) {
    F a{2,-3,5,7,-11,13},b{2,7,-1,3,5,-2,1,6,4,0,-3,2},x{2,3,-5,7};
    run(2,3,4,a,b,x); run(2,3,4,a,b,x,2); run(2,3,4,a,b,{1},1);
    run(2,0,3,{},{},{1,2,3});
  } else {
    auto shaped=[](Shape m,Shape k,const F &a,const F &x) {
      if(mode==0) run(m,k,0,a,{},x);
      else { F t(k*m); for(Shape i=0;i<m;++i) for(Shape j=0;j<k;++j) t[j*m+i]=a[i*k+j];
        run(k,m,0,t,{},x); }
    };
    shaped(2,3,{2,3,5,7,11,13},{17,19,23});
    shaped(2,0,{},{}); shaped(0,3,{},{1,2,3});
    shaped(1,3,{16777216.F,1.F,-16777216.F},{1,1,1});
    shaped(1,2,{-1.F,0x1.000002p0F},{1.F,0x1.fffffcp-1F});
    // Exercise the main loop and remainder of the issued scalar schedules.
    // Place the cancellation triple at every possible start, including
    // across groups. Ordered f32 gives +0, whereas grouping the big terms
    // first leaves 1. Test both orientations with the same logical rows.
    for (Shape width : {8,11}) {
      F a((width-2)*width,0.F);
      for (Shape i=0;i+2<width;++i) {
        a[i*width+i]=16777216.F;
        a[i*width+i+1]=1.F;
        a[i*width+i+2]=-16777216.F;
      }
      shaped(width-2,width,a,F(width,1.F));
      // At each noninitial step the unrounded product is 1 - 2^-46.
      // Fusing its addition to -1 leaves -2^-46 instead of +0.
      for (Shape j=1;j<width;++j) {
        F row(width,0.F), weights(width,1.F);
        row[j-1]=-1.F;
        row[j]=0x1.000002p0F;
        weights[j]=0x1.fffffcp-1F;
        shaped(1,width,row,weights);
      }
    }
    const float inf=std::numeric_limits<float>::infinity(), sub=std::numeric_limits<float>::denorm_min();
    shaped(3,1,{inf,sub,-0.F},{1.F}); shaped(1,1,{0.F},{inf});
    run(2,3,0,{2,3,5,7,11,13},{},{1},1);
  }
  std::printf("GEMV mode=%d cases=%u passed\n",mode,count);
}
