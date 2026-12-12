// Runtime tests only: these physical symbols are deliberate test doubles.
#include "closed_host_v1.h"
#include "../support/closed_fp_fixture.h"
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
namespace h=matcore::mdslc::runtime::closed_host_v1;
constexpr auto strict=h::Numeric::strict_f32;
constexpr auto forced=h::Candidate::generated_strict;
static void check(bool ok,const char *why) {
  if (!ok) { std::fprintf(stderr,"FAIL: %s\n",why); std::abort(); }
}
static h::Value matrix(float *p,std::uint64_t rows,std::uint64_t cols,std::uint64_t capacity) {
  h::Session s; h::Value v;
  check(bool(s.read(1,{p,rows,cols,capacity,h::Access::read_only},v)),"snapshot legacy matrix");
  return v;
}
#if defined(MDSLC_TEST_MATRIX_SLOTS)
#include "unused_scalar_vector_slots.h"
struct M3;
extern "C" void _mlir_ciface___matcore_strict_rank3_add_f32_v1(M3*,M3*,M3*) { std::abort(); }
extern "C" float _mlir_ciface___matcore_strict_rank3_sum_f32_v1(M3*) { std::abort(); }
struct M2 { float *base,*data; std::int64_t offset,sizes[2],strides[2]; };
static std::int64_t count(const M2 &m) {
  check(m.base==m.data && m.offset==0 && m.strides[0]==m.sizes[1] && m.strides[1]==1,"M2 ABI");
  return m.sizes[0]*m.sizes[1];
}
static bool corrupt=false;
extern "C" void _mlir_ciface___matcore_strict_matrix_add_vs_f32_v1(M2 *x,float s,M2 *out) {
  auto n=count(*x); check(count(*out)==n && x->data!=out->data,"add private destination");
  for (std::int64_t i=0;i<n;++i) out->data[i]=x->data[i]+s;
  if (corrupt) std::fesetround(FE_DOWNWARD);
}
extern "C" void _mlir_ciface___matcore_strict_matrix_mul_vv_f32_v1(M2 *x,M2 *y,M2 *out) {
  auto n=count(*x); check(count(*out)==n && count(*y)==n && x->data!=out->data && y->data!=out->data,"mul private destination");
  for (std::int64_t i=0;i<n;++i) out->data[i]=x->data[i]*y->data[i];
}
extern "C" float _mlir_ciface___matcore_strict_matrix_sum_f32_v1(M2 *x) {
  float r=0; auto n=count(*x); for (std::int64_t i=0;i<n;++i) r+=x->data[i];
  if (corrupt) std::fesetround(FE_DOWNWARD);
  return r;
}
#endif
int main() {
  // Row-major yields 3, first-axis-fastest would yield 4.
  float data[]={0x1p24F,1,-0x1p24F,-0x1p24F,3,0x1p24F}; auto x=matrix(data,2,3,6),other=matrix(data,3,2,6);
  auto empty=matrix(nullptr,0,INT64_MAX,0),empty2=matrix(nullptr,INT64_MAX,0,0);
  auto out=x; float scalar=17;
  h::Session shape({forced});
  check(shape.matrixMul(1,x,other,strict,out).code==h::Code::shape_mismatch &&
        out.data()==x.data() && !shape.allocationAttemptsForTesting(),"equal-count but unequal axes");
  h::Session emptyMismatch({forced});
  check(emptyMismatch.matrixMul(1,empty,empty2,strict,out).code==h::Code::shape_mismatch,"unequal empty axes");
  h::Session numeric({forced});
  check(numeric.matrixSum(1,empty,h::Numeric::reassociate_f32,scalar).code==h::Code::candidate_incompatible &&
        scalar==17,"no empty numeric bypass");
  h::Session s({forced});
#if defined(MDSLC_TEST_MATRIX_SLOTS)
  check(bool(s.matrixAdd(1,x,2,strict,out)) && out.rows()==2 && out.columns()==3 && out.data()[1]==3,"matrix + true scalar");
  check(bool(s.matrixMul(2,x,x,strict,out)) && out.data()[4]==9 && x.data()[4]==3,"fresh matrix pointwise product");
  auto allocations=s.allocationAttemptsForTesting();
  check(bool(s.matrixSum(3,x,strict,scalar)) && scalar==3 && s.allocationAttemptsForTesting()==allocations,"row-major sum without value allocation");
  check(bool(s.matrixAdd(4,empty,1,strict,out)) && out.rows()==0 && out.columns()==INT64_MAX &&
        !s.candidateReport().invocation_attempted,"empty map preserves shape");
  check(bool(s.matrixSum(5,empty,strict,scalar)) && std::bit_cast<unsigned>(scalar)==0 &&
        !s.candidateReport().invocation_attempted,"empty sum is positive zero");
  for (unsigned n:{1u,2u}) {
    h::Session f({forced}); f.configureForTesting({n}); out=x;
    check(f.matrixMul(1,x,x,strict,out).code==h::Code::allocation_failure && out.data()==x.data() &&
          !f.candidateReport().invocation_attempted,"private allocation failures precede execution");
  }
  auto saved=closed_fp_fixture::snapshot(); corrupt=true; scalar=17; out=x;
  check(s.matrixSum(6,x,strict,scalar).code==h::Code::candidate_failure && scalar==17 &&
        closed_fp_fixture::snapshot()==saved,"restore FP without issuing a scalar on fault");
  h::Session f({forced});
  check(f.matrixAdd(1,x,1,strict,out).code==h::Code::candidate_failure && out.data()==x.data() &&
        closed_fp_fixture::snapshot()==saved,"restore FP without issuing a matrix on fault");
#else
  check(s.matrixAdd(1,empty,1,strict,out).code==h::Code::candidate_unavailable && out.data()==x.data() &&
        !s.allocationAttemptsForTesting(),"stock cannot issue empty add");
  h::Session mul({forced}),sum({forced});
  check(mul.matrixMul(1,empty,empty,strict,out).code==h::Code::candidate_unavailable,"stock cannot issue empty mul");
  check(sum.matrixSum(1,empty,strict,scalar).code==h::Code::candidate_unavailable && scalar==17,"stock cannot issue empty sum");
#endif
}
