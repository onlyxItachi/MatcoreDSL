// Runtime ABI/guards only; strong symbols below are test doubles, not MLIR evidence.
#include "closed_host_v1.h"
#include "../support/closed_fp_fixture.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <limits>
namespace h=matcore::mdslc::runtime::closed_host_v1;
using Shape=std::array<std::uint64_t,3>;
constexpr auto strict=h::Numeric::strict_f32;
constexpr auto forced=h::Candidate::generated_strict;
static void check(bool ok,const char *why) {
  if (!ok) { std::fprintf(stderr,"FAIL: %s\n",why); std::abort(); }
}
static h::Value snapshot(float *p,Shape dims,std::uint64_t count) {
  h::Session sess; h::Value out;
  h::RankedResourceView v{p,3,dims.data(),count,h::Access::read_only,h::DType::F32};
  check(bool(sess.readRanked(1,v,3,dims.data(),out)),"valid dense snapshot");
  return out;
}
#if defined(MDSLC_TEST_RANK3_SLOTS)
struct M1; struct M3 { float *allocated,*aligned; std::int64_t offset,sizes[3],strides[3]; };
extern "C" float _mlir_ciface___matcore_strict_dot_f32_v1(M1*,M1*) { std::abort(); }
extern "C" float __matcore_strict_scalar_add_f32_v1(float,float) { std::abort(); }
extern "C" float __matcore_strict_scalar_mul_f32_v1(float,float) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_add_vv_f32_v1(M1*,M1*,M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vv_f32_v1(M1*,M1*,M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_add_vs_f32_v1(M1*,float,M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vs_f32_v1(M1*,float,M1*) { std::abort(); }
extern "C" float _mlir_ciface___matcore_strict_vector_sum_f32_v1(M1*) { std::abort(); }
static bool corrupt;
static std::int64_t count(const M3 &m) {
  check(m.offset==0 && m.allocated==m.aligned && m.strides[2]==1 &&
        m.strides[1]==m.sizes[2] && m.strides[0]==m.sizes[1]*m.sizes[2],"M3 dense ABI");
  return m.sizes[0]*m.strides[0];
}
extern "C" void _mlir_ciface___matcore_strict_rank3_add_f32_v1(M3 *a,M3 *b,M3 *c) {
  const auto n=count(*a);
  check(count(*b)==n && count(*c)==n && a->aligned!=c->aligned && b->aligned!=c->aligned,"owned destination");
  for (std::int64_t i=0;i<n;++i) c->aligned[i]=a->aligned[i]+b->aligned[i];
  if (corrupt) std::fesetround(FE_DOWNWARD);
}
extern "C" float _mlir_ciface___matcore_strict_rank3_sum_f32_v1(M3 *a) {
  float out=0; const auto n=count(*a);
  for (std::int64_t i=0;i<n;++i) out+=a->aligned[i];
  if (corrupt) std::fesetround(FE_DOWNWARD);
  return out;
}
#endif
int main() {
  float p[24]={2,-3,5}; auto x=snapshot(p,{2,3,4},24),y=snapshot(p,{4,3,2},24);
  h::Value out=x;
  h::Session mismatch({forced}); mismatch.configureForTesting({1});
  check(mismatch.addRank3(1,x,y,strict,out).code==h::Code::shape_mismatch && out.data()==x.data() &&
      !mismatch.allocationAttemptsForTesting(),"equal products, unequal axes");
  auto empty=snapshot(nullptr,{0,INT64_MAX,2},0),other=snapshot(nullptr,{0,2,INT64_MAX},0);
  h::Session badEmpty({forced}); check(badEmpty.addRank3(1,empty,other,strict,out).code==h::Code::shape_mismatch,
      "empty shapes still compare every axis");
  h::Session badDim; const Shape overflow{0,UINT64_MAX,2};
  check(badDim.readRanked(1,{nullptr,3,overflow.data(),0,h::Access::read_only,h::DType::F32},3,overflow.data(),out)
      .code==h::Code::extent_overflow && out.data()==x.data(),"overflowing axis cannot hide behind zero");
  auto exact=h::Session({forced}); float scalar=123;
#if defined(MDSLC_TEST_RANK3_SLOTS)
  for (std::uint64_t n : {1u,2u,3u}) {
    h::Session f({forced}); f.configureForTesting({n});
    check(f.addRank3(1,x,x,strict,out).code==h::Code::allocation_failure && out.data()==x.data() &&
          !f.candidateReport().invocation_attempted,"header/shape/elements fault before output");
  }
  h::Session emptyFault({forced}); emptyFault.configureForTesting({2});
  check(emptyFault.addRank3(1,empty,empty,strict,out).code==h::Code::allocation_failure &&
        out.data()==x.data(),"huge empty shape allocation still fails");
  check(bool(exact.addRank3(1,x,x,strict,out)) && out.rank()==3 && out.extent(1)==3 && out.data()[1]==-6,"R3 add");
  check(bool(exact.addRank3(2,empty,empty,strict,out)) && out.rank()==3 && out.extent(1)==INT64_MAX &&
        !exact.candidateReport().invocation_attempted,"huge empty must not construct suffix strides");
  check(bool(exact.sumRank3(3,empty,strict,scalar)) && std::bit_cast<unsigned>(scalar)==0 &&
        !exact.candidateReport().invocation_attempted,"empty sum +0");
  float hvals[]={0x1p24F,-2,1,-0x1p24F,4,-.25F,.5F,-4};
  auto tensorH=snapshot(hvals,{2,2,2},8);
  auto allocations=exact.allocationAttemptsForTesting();
  check(bool(exact.sumRank3(4,tensorH,strict,scalar)) && scalar==-.75F && exact.allocationAttemptsForTesting()==allocations,
        "fold result has no tensor allocation");
  const auto prior=closed_fp_fixture::snapshot(); corrupt=true; scalar=123;
  check(exact.sumRank3(5,tensorH,strict,scalar).code==h::Code::candidate_failure && scalar==123 &&
        closed_fp_fixture::snapshot()==prior,"corrupt controls restore before failure; scalar untouched");
  h::Session failed({forced}); out=x;
  check(failed.addRank3(1,x,x,strict,out).code==h::Code::candidate_failure && out.data()==x.data() &&
        closed_fp_fixture::snapshot()==prior,"corrupt controls leave tensor untouched");
#else
  check(exact.addRank3(1,empty,empty,strict,out).code==h::Code::candidate_unavailable && out.data()==x.data() &&
      !exact.allocationAttemptsForTesting(),"stock cannot even issue empty add");
  h::Session noSum({forced});
  check(noSum.sumRank3(1,empty,strict,scalar).code==h::Code::candidate_unavailable && scalar==123,
      "stock cannot even issue empty sum");
#endif
}
