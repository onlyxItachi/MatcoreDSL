// Runtime contracts only. The three strong symbols in the slot configuration
// are test doubles, not generated arithmetic or executable-artifact evidence.
#include "closed_host_v1.h"
#include "../support/closed_fp_fixture.h"
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace h=matcore::mdslc::runtime::closed_host_v1;
constexpr auto strict=h::Numeric::strict_f32;
constexpr auto generated=h::Candidate::generated_strict;
static unsigned checks;
static void check(bool ok,const char *why) {
  ++checks;
  if (!ok) { std::fprintf(stderr,"FAIL: %s\n",why); std::abort(); }
}
static h::RankedResourceView destination(float *p) {
  return {p,0,nullptr,1,h::Access::read_write,h::DType::F32};
}
static h::Value vector(float *p,std::uint64_t n) {
  h::Session s; h::Value out;
  check(bool(s.readRanked(1,{p,1,&n,n,h::Access::read_only,h::DType::F32},1,&n,out)),"vector snapshot");
  return out;
}
#if defined(MDSLC_TEST_SCALAR_SLOTS)
struct M1 { float *allocated,*aligned; std::int64_t offset,size,stride; };
static bool corrupt;
extern "C" float _mlir_ciface___matcore_strict_dot_f32_v1(M1 *x,M1 *w) {
  check(x->size==w->size && x->offset==0 && w->offset==0 && x->stride==1 && w->stride==1,"DOT descriptor ABI");
  float result=0;
  for (std::int64_t i=0;i<x->size;++i) {
    volatile float term=x->aligned[i]*w->aligned[i]; result=result+term;
  }
  return result;
}
extern "C" float __matcore_strict_scalar_mul_f32_v1(float a,float b) {
  if (corrupt) std::fesetround(FE_UPWARD);
  return a*b;
}
extern "C" float __matcore_strict_scalar_add_f32_v1(float a,float b) { return a+b; }
#endif
int main() {
  float bytes=19, out=997; auto view=destination(&bytes);
  h::Session pub;
  check(bool(pub.publishScalar(1,-0.F,view)) && std::bit_cast<unsigned>(bytes)==0x80000000,"signed-zero publication");
  check(bool(pub.observeRanked(2,view)),"rank-zero observation");
  auto held=pub.observation(0); bytes=133;
  check(held.valid() && held.rank()==0 && held.data() && std::signbit(held.data()[0]),"owned scalar tensor observation");
  view.capacity_elements=0;
  auto failure=pub.publishScalar(3,3,view);
  check(failure.code==h::Code::insufficient_capacity && failure.completed_effect_frontier==2 &&
        failure.publications==1 && failure.observations==1 && bytes==133,"no store after capacity failure");
  h::Session rank; std::uint64_t one=1; view=destination(&bytes); view.rank=1; view.extents=&one;
  check(rank.publishScalar(1,1,view).code==h::Code::shape_mismatch && bytes==133,"rank-one is not scalar destination");
  h::Session readOnly; view=destination(&bytes); view.access=h::Access::read_only;
  check(!readOnly.publishScalar(1,123,view) && bytes==133 && !readOnly.status().publications,
      "read-only scalar destination retained");
  float xvals[]={3,7}; auto x=vector(xvals,2), shortv=vector(xvals,1), empty=vector(nullptr,0);
  h::Session bad({generated});
  check(bad.dot(1,x,shortv,strict,out).code==h::Code::shape_mismatch && out==997,"DOT cardinality before leaf");
  check(!bad.scalarAdd(2,1,1,strict,out) && out==997,"sticky scalar refusal");
  h::Session policy;
  check(policy.scalarMul(1,2,3,strict,out).code==h::Code::candidate_incompatible && out==997,"no native fallback");
  h::Session numerical({generated});
  check(numerical.scalarAdd(1,2,3,h::Numeric::reassociate_f32,out).code==h::Code::candidate_incompatible &&
      out==997,"strict selection does not silently accept relaxed semantics");
  h::Session s({generated});
  // There are no owned scalar allocations: injection at the first allocation
  // must not prevent issuing a dot, product, sum or scalar publication.
  s.configureForTesting({1});
#if defined(MDSLC_TEST_SCALAR_SLOTS)
  check(bool(s.dot(1,x,x,strict,out)) && out==58 && s.candidateReport().value_issued,"DOT scalar result");
  check(bool(s.dot(2,empty,empty,strict,out)) && std::bit_cast<unsigned>(out)==0 &&
      !s.candidateReport().invocation_attempted,"zero-reduction positive zero");
  auto saved=std::fegetround();
  check(saved!=-1 && std::fesetround(FE_DOWNWARD)==0,"set caller rounding");
  auto before=closed_fp_fixture::snapshot();
  check(bool(s.scalarAdd(3,1.F,0x1.8p-24F,strict,out)) && std::bit_cast<unsigned>(out)==0x3f800001,"add at RNE");
  check(closed_fp_fixture::snapshot()==before,"success restores FP state");
  check(bool(s.scalarMul(4,-0.F,1.F,strict,out)) && std::signbit(out),"negative zero is success, not status");
  check(bool(s.scalarMul(5,0.F,std::numeric_limits<float>::infinity(),strict,out)) && std::isnan(out),"NaN is success");
  check(bool(s.publishScalar(6,out,destination(&bytes))) && std::isnan(bytes) &&
      s.allocationAttemptsForTesting()==0,"heap-free successful scalar chain and publication");
  const auto beforeFault=closed_fp_fixture::snapshot();
  out=997; corrupt=true;
  auto failed=s.scalarMul(7,4,8,strict,out);
  check(failed.code==h::Code::candidate_failure && failed.failed_frontier==7 && out==997 &&
      !s.candidateReport().value_issued && closed_fp_fixture::snapshot()==beforeFault,"bad FP control leaves out untouched");
  check(std::fesetround(saved)==0,"restore caller rounding");
#else
  check(s.dot(1,empty,empty,strict,out).code==h::Code::candidate_unavailable && out==997,"empty DOT requires slot owner");
  h::Session missing({generated});
  check(missing.scalarAdd(1,1,2,strict,out).code==h::Code::candidate_unavailable && out==997,"stock kit has no scalar slot");
#endif
  std::printf("%u scalar-adapter assertions (no generated execution)\n",checks);
}
