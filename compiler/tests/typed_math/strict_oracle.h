// Independent Linux x86-64 consumer appended after a real source region.
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using F = std::vector<float>;
using V = m::tensor_view<float,1>;
using S = m::tensor_view<float,0>;
static void need(bool ok,const char *message) {
  if (!ok) { std::fprintf(stderr,"scalar oracle: %s\n",message); std::abort(); }
}
static float times(float a,float b) { volatile float result=a*b; return result; }
static float plus(float a,float b) { volatile float result=a+b; return result; }
static float inner(const F &x,const F &y) {
  float d=0.0F;
  for (std::size_t j=0;j<x.size();++j) d=plus(d,times(x[j],y[j]));
  return d;
}
static bool same(float a,float b) {
  return std::isnan(a) ? std::isnan(b) : std::bit_cast<unsigned>(a)==std::bit_cast<unsigned>(b);
}
static V vec(float *data,m::Shape length,m::Shape capacity) {
  return {data,{length},capacity,m::Access::read_write};
}
static S one(float *data,m::Shape capacity=1) { return {data,capacity,m::Access::read_write}; }
static std::fenv_t env() {
  std::fenv_t value{}; need(std::fegetenv(&value)==0,"read fenv"); return value;
}
template<class C> static auto checked(C call) {
  const auto saved=env();
  need(std::fesetround(FE_DOWNWARD)==0 && std::feraiseexcept(FE_INEXACT)==0,"prepare caller fenv");
  auto flush=env(); flush.__mxcsr|=0x8040U;
  need(std::fesetenv(&flush)==0,"enable FTZ and DAZ");
  const auto before=env();
  auto result=call();
  const auto after=env();
  need(std::fesetenv(&saved)==0 && before.__control_word==after.__control_word &&
       before.__status_word==after.__status_word && before.__mxcsr==after.__mxcsr,"caller FP environment changed");
  return result;
}
static void observed(const m::Observation &o,float expected) {
  need(o.valid() && o.rank()==0 && o.extent(0)==0 && o.rows()==0 && o.columns()==0 &&
       o.data() && same(expected,o.data()[0]),"wrong owned rank-zero observation");
}
static void done(const m::Result &r,unsigned f,unsigned count) {
  need(r.ok() && r.completed_frontier()==f && r.publication_count()==count &&
       r.observation_count()==count && !r.failed_frontier(),"wrong success prefix");
}
static void failed(const m::Result &r,unsigned f,m::Error err,unsigned effects,unsigned count,unsigned line) {
  need(!r.ok() && r.error()==err && r.failed_frontier()==f && r.completed_frontier()==f-1 &&
       r.completed_effect_frontier()==effects && r.publication_count()==count && r.observation_count()==count &&
       r.failure_location().file && r.failure_location().line==line,"wrong failure prefix or source site");
}
