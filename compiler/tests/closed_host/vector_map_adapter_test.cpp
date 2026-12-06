// Adapter contracts only. Strong test doubles are not generated math.
#include "closed_host_v1.h"
#include "../support/closed_fp_fixture.h"
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace h=matcore::mdslc::runtime::closed_host_v1;
constexpr auto strict=h::Numeric::strict_f32;
constexpr auto generated=h::Candidate::generated_strict;
static unsigned checks;
static void check(bool v,const char *why) {
  ++checks; if (!v) { std::fprintf(stderr,"FAIL: %s\n",why); std::abort(); }
}
static h::Value vector(float *p,std::uint64_t n) {
  h::Session session; h::Value x;
  check(bool(session.readRanked(1,{p,1,&n,n,h::Access::read_only,h::DType::F32},1,&n,x)),"snapshot");
  return x;
}
#if defined(MDSLC_TEST_VECTOR_SLOTS)
struct M1 { float *allocated,*aligned; std::int64_t offset,size,stride; };
extern "C" float _mlir_ciface___matcore_strict_dot_f32_v1(M1 *,M1 *) { std::abort(); }
extern "C" float __matcore_strict_scalar_add_f32_v1(float,float) { std::abort(); }
extern "C" float __matcore_strict_scalar_mul_f32_v1(float,float) { std::abort(); }
static bool breakControl;
static void descriptor(M1 *a) {
  check(a->allocated==a->aligned && a->offset==0 && a->stride==1 && a->size>0,"dense nonempty descriptor");
}
template<bool mul,class R> static void map(M1 *x,R rhs,M1 *y) {
  descriptor(x); descriptor(y);
  check(x->size==y->size && x->aligned!=y->aligned,"caller-owned disjoint destination");
  if constexpr (!std::is_same_v<R,float>) {
    descriptor(rhs); check(x->size==rhs->size && rhs->aligned!=y->aligned,"VV shapes");
  }
  for (std::int64_t i=0;i<x->size;++i) {
    float t;
    if constexpr (std::is_same_v<R,float>) t=rhs; else t=rhs->aligned[i];
    y->aligned[i]=mul ? x->aligned[i]*t : x->aligned[i]+t;
  }
  if (breakControl) std::fesetround(FE_UPWARD);
}
extern "C" void _mlir_ciface___matcore_strict_vector_add_vv_f32_v1(M1 *x,M1 *w,M1 *y) { map<false>(x,w,y); }
extern "C" void _mlir_ciface___matcore_strict_vector_add_vs_f32_v1(M1 *x,float w,M1 *y) { map<false>(x,w,y); }
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vv_f32_v1(M1 *x,M1 *w,M1 *y) { map<true>(x,w,y); }
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vs_f32_v1(M1 *x,float w,M1 *y) { map<true>(x,w,y); }
extern "C" float _mlir_ciface___matcore_strict_vector_sum_f32_v1(M1 *x) {
  descriptor(x); float v=0; for (std::int64_t i=0;i<x->size;++i) v+=x->aligned[i];
  if (breakControl) std::fesetround(FE_UPWARD);
  return v;
}
#endif
int main() {
  float source[]={2,-3,5}; auto x=vector(source,3),one=vector(source,1),empty=vector(nullptr,0);
  h::Value out=x; float s=123;
  h::Session wrong({generated}); wrong.configureForTesting({1});
  check(wrong.elementwiseAdd(1,x,one,strict,out).code==h::Code::shape_mismatch && !wrong.allocationAttemptsForTesting() &&
      out.data()==x.data(),"VV mismatch before allocation, out unchanged");
  check(!wrong.sum(2,x,strict,s) && s==123,"sticky failure before scalar output");
  h::Session policy;
  check(policy.elementwiseMul(1,empty,2,strict,out).code==h::Code::candidate_incompatible,"policy before empty");
  h::Session invalid({generated}); h::Value absent;
  check(invalid.sum(1,absent,strict,s).code==h::Code::invalid_value && s==123,"invalid vector keeps scalar slot");
  h::Session mode({generated});
  check(mode.elementwiseMul(1,x,x,h::Numeric::reassociate_f32,out).code==h::Code::candidate_incompatible &&
      out.data()==x.data(),"relaxed map rejected");
  h::Session run({generated});
#if defined(MDSLC_TEST_VECTOR_SLOTS)
  h::Session allocation({generated}); allocation.configureForTesting({1});
  check(allocation.elementwiseAdd(1,empty,3,strict,out).code==h::Code::allocation_failure &&
      out.data()==x.data(),"empty tensor still needs owning handle");
  check(bool(run.elementwiseAdd(1,x,x,strict,out)) && out.data()[1]==-6 && out.data()!=x.data() &&
      run.candidateReport().actual==h::Implementation::vector_add_vv,"same vector in both inputs");
  check(bool(run.elementwiseMul(2,out,0.5F,strict,out)) && out.data()[1]==-3 &&
      run.candidateReport().actual==h::Implementation::vector_mul_vs,"same value handle for input/output");
  check(bool(run.elementwiseMul(3,out,x,strict,out)) && out.data()[1]==9 &&
      run.candidateReport().actual==h::Implementation::vector_mul_vv,"VV multiplication");
  check(bool(run.elementwiseAdd(4,out,1,strict,out)) && out.data()[1]==10 &&
      run.candidateReport().actual==h::Implementation::vector_add_vs,"scalar RHS add");
  auto allocations=run.allocationAttemptsForTesting();
  check(bool(run.sum(5,out,strict,s)) && s==41 && run.allocationAttemptsForTesting()==allocations,"heap-free scalar sum");
  check(bool(run.sum(6,empty,strict,s)) && std::bit_cast<unsigned>(s)==0 &&
      !run.candidateReport().invocation_attempted,"empty sum positive zero without call");
  check(bool(run.elementwiseMul(7,empty,empty,strict,out)) && out.valid() && out.extent(0)==0 &&
      !run.candidateReport().invocation_attempted,"owned empty result without call");
  auto before=closed_fp_fixture::snapshot(); breakControl=true; out=x; s=321;
  check(run.elementwiseAdd(8,x,1,strict,out).code==h::Code::candidate_failure && out.data()==x.data() &&
      !run.candidateReport().value_issued && before==closed_fp_fixture::snapshot(),"corrupt FP: map output discarded");
  h::Session corrupt({generated});
  check(corrupt.sum(1,x,strict,s).code==h::Code::candidate_failure && s==321 &&
      before==closed_fp_fixture::snapshot(),"corrupt FP: reduction output discarded");
#else
  check(run.elementwiseMul(1,empty,empty,strict,out).code==h::Code::candidate_unavailable &&
      out.data()==x.data() && !run.allocationAttemptsForTesting(),"stock cannot issue empty map");
  h::Session missing({generated});
  check(missing.sum(1,empty,strict,s).code==h::Code::candidate_unavailable && s==123,"stock cannot issue empty sum");
#endif
  std::printf("%u adapter assertions, no generated math\n",checks);
}
