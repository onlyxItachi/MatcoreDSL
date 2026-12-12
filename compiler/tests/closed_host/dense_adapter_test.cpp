// Checked runtime and strong-slot doubles only. No generated-leaf execution.
#include "closed_host_v1.h"
#include "../support/closed_fp_fixture.h"
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <type_traits>

namespace h=matcore::mdslc::runtime::closed_host_v1;
using I=h::Implementation;
using V=h::Value;
constexpr auto forced=h::Candidate::generated_strict;
constexpr auto strict=h::Numeric::strict_f32;
static void check(bool ok,const char *why) {
  if (!ok) { std::fprintf(stderr,"FAIL: %s\n",why); std::abort(); }
}
static V snapshot(std::initializer_list<std::uint64_t> shape,float *data=nullptr) {
  h::Session s;
  h::RankedResourceView view{data,shape.size(),shape.begin(),data?12u:0u,h::Access::read_only,h::DType::F32};
  V x;
  check(bool(s.readRanked(1,view,view.rank,view.extents,x)),"dense snapshot");
  return x;
}

#if defined(MDSLC_TEST_DENSE_SLOTS)
#include "unused_scalar_vector_slots.h"
template<unsigned Rank> struct Memref {
  float *allocated,*aligned;
  std::int64_t offset,sizes[Rank],strides[Rank];
};
using M2=Memref<2>;
using M3=Memref<3>;
// A call to any older slot would be the wrong realization.
extern "C" void _mlir_ciface___matcore_strict_rank3_add_f32_v1(M3*,M3*,M3*) { std::abort(); }
extern "C" float _mlir_ciface___matcore_strict_rank3_sum_f32_v1(M3*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_matrix_add_vs_f32_v1(M2*,float,M2*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_matrix_mul_vv_f32_v1(M2*,M2*,M2*) { std::abort(); }
extern "C" float _mlir_ciface___matcore_strict_matrix_sum_f32_v1(M2*) { std::abort(); }
static bool corrupt;
template<unsigned Rank> static void inspect(const Memref<Rank> &m) {
  check(m.allocated && m.allocated==m.aligned && !m.offset,"owned nonempty dense descriptor");
  std::int64_t stride=1;
  for (unsigned axis=Rank;axis--;) {
    const int extent=axis==0?2:Rank==2?6:axis==1?3:2;
    check(m.sizes[axis]==extent && m.strides[axis]==stride,"logical axes and dense strides");
    stride*=extent;
  }
}
template<bool Mul,unsigned Rank,class Right> static void map(Memref<Rank> *x,Right rhs,Memref<Rank> *y) {
  inspect(*x); inspect(*y);
  check(x->aligned!=y->aligned,"private output");
  if constexpr (!std::is_same_v<Right,float>) {
    inspect(*rhs);
    check(rhs->aligned!=y->aligned,"output does not alias RHS");
  }
  for (unsigned i=0;i<12;++i) {
    float r;
    if constexpr (std::is_same_v<Right,float>) r=rhs;
    else r=rhs->aligned[i];
    y->aligned[i]=Mul?x->aligned[i]*r:x->aligned[i]+r;
  }
  if (corrupt) std::fesetround(FE_UPWARD);
}
extern "C" void _mlir_ciface___matcore_strict_matrix_add_vv_f32_v1(M2 *x,M2 *b,M2 *y) {map<false>(x,b,y);}
extern "C" void _mlir_ciface___matcore_strict_matrix_mul_vs_f32_v1(M2 *x,float b,M2 *y) {map<true>(x,b,y);}
extern "C" void _mlir_ciface___matcore_strict_rank3_add_vs_f32_v1(M3 *x,float b,M3 *y) {map<false>(x,b,y);}
extern "C" void _mlir_ciface___matcore_strict_rank3_mul_vv_f32_v1(M3 *x,M3 *b,M3 *y) {map<true>(x,b,y);}
extern "C" void _mlir_ciface___matcore_strict_rank3_mul_vs_f32_v1(M3 *x,float b,M3 *y) {map<true>(x,b,y);}
#endif

int main() {
  float a[12]={2,-3,4},b[12]={7,5,-2};
  const auto m=snapshot({2,6},a),n=snapshot({2,6},b),mp=snapshot({6,2},b);
  const auto x=snapshot({2,3,2},a),w=snapshot({2,3,2},b),xp=snapshot({2,2,3},b);
  const auto em=snapshot({0,INT64_MAX}),et=snapshot({0,INT64_MAX,INT64_MAX});
  V out=m;
  h::Session badM({forced}),badT({forced}),emptyM({forced}),emptyT({forced});
  check(badM.matrixAdd(1,m,mp,strict,out).code==h::Code::shape_mismatch &&
        badT.mulRank3(1,x,xp,strict,out).code==h::Code::shape_mismatch &&
        !badM.allocationAttemptsForTesting() && !badT.allocationAttemptsForTesting(),"per-axis checks before allocation");
  check(emptyM.matrixAdd(1,em,snapshot({INT64_MAX,0}),strict,out).code==h::Code::shape_mismatch &&
        emptyT.mulRank3(1,et,snapshot({0,INT64_MAX,1}),strict,out).code==h::Code::shape_mismatch &&
        out.data()==m.data(),"equal empty counts do not erase shape failures");

  auto exercise=[&](I slot,float expected,auto apply) {
    const bool matrix=slot==I::matrix_add_vv || slot==I::matrix_mul_vs;
    const auto &left=matrix?m:x, &right=matrix?n:w, &empty=matrix?em:et;
    V result=left;
    h::Session run({forced}),zero({forced}),wrong({forced}),policy;
    check(apply(wrong,matrix?x:m,right,result).code==h::Code::shape_mismatch &&
          apply(policy,empty,empty,result).code==h::Code::candidate_incompatible &&
          result.data()==left.data(),"wrong rank and unsupported empty policy fail before issue");
#if defined(MDSLC_TEST_DENSE_SLOTS)
    check(bool(apply(run,left,right,result)) && result.data()[1]==expected && left.data()[1]==-3 &&
          run.candidateReport().actual==slot && run.candidateReport().value_issued &&
          run.candidateReport().invocation_attempted,"exact checked dense slot");
    check(bool(apply(zero,empty,empty,result)) && !zero.candidateReport().invocation_attempted &&
          result.rank()==empty.rank() && result.extent(0)==0 && result.extent(empty.rank()-1)==INT64_MAX,
          "empty maps preserve axes without forming suffix strides");
    result=left;
    for (unsigned i=1;i<=(matrix?2u:3u);++i) {
      h::Session fault({forced}); fault.configureForTesting({i});
      check(apply(fault,left,right,result).code==h::Code::allocation_failure &&
            !fault.candidateReport().invocation_attempted && result.data()==left.data(),"allocation before invocation");
    }
    h::Session fault({forced});
    const auto prior=closed_fp_fixture::snapshot();
    corrupt=true;
    check(apply(fault,left,right,result).code==h::Code::candidate_failure &&
          fault.candidateReport().invocation_attempted && !fault.candidateReport().value_issued &&
          result.data()==left.data() && closed_fp_fixture::snapshot()==prior,"FP failure discards output and restores controls");
    corrupt=false;
#else
    (void)expected;
    check(apply(run,left,right,result).code==h::Code::candidate_unavailable &&
          apply(zero,empty,empty,result).code==h::Code::candidate_unavailable &&
          !run.allocationAttemptsForTesting() && !zero.allocationAttemptsForTesting() &&
          result.data()==left.data(),"a missing slot cannot issue even an empty value");
#endif
  };
  exercise(I::matrix_add_vv,2,[](h::Session &s,const V &l,const V &r,V &y){return s.matrixAdd(1,l,r,strict,y);});
  exercise(I::matrix_mul_vs,-1.5F,[](h::Session &s,const V &l,const V &,V &y){return s.matrixMul(1,l,0.5F,strict,y);});
  exercise(I::rank3_add_vs,-2.5F,[](h::Session &s,const V &l,const V &,V &y){return s.addRank3(1,l,0.5F,strict,y);});
  exercise(I::rank3_mul_vv,-15,[](h::Session &s,const V &l,const V &r,V &y){return s.mulRank3(1,l,r,strict,y);});
  exercise(I::rank3_mul_vs,-1.5F,[](h::Session &s,const V &l,const V &,V &y){return s.mulRank3(1,l,0.5F,strict,y);});
}
