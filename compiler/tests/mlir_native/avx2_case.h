// Shared only by the ordinary source and the separately linked report probe.
#include <array>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#pragma STDC FP_CONTRACT OFF
namespace avx_case {
namespace md = matcore::mdsl;
void check(bool v) { if (!v) throw std::runtime_error("forced AVX2 source oracle failed"); }
unsigned called = 0;
// Real host definitions of both source-private DSO leaf names. They must
// remain callable by ordinary host code, never by the candidate adapter.
extern "C" __attribute__((noinline)) void host_leaf(void*,void*,void*) asm("__matcore_strict_gemm_f32_avx2_v1");
extern "C" __attribute__((noinline)) void host_wrap(void*,void*,void*) asm("_mlir_ciface___matcore_strict_gemm_f32_avx2_v1");
extern "C" void host_leaf(void*,void*,void*) { ++called; }
extern "C" void host_wrap(void*,void*,void*) { ++called; }
void run(bool available) {
  constexpr unsigned n = 129;
  std::array<float,8> a{-1,0x1.000002p0f,0,0, 0x1p24f,1,-0x1p24f,1}, prefix{};
  const auto original_a = a;
  std::array<float,4*n> b{};
  std::array<float,n*n> d{};
  std::array<float,2*n+2> e{}; e.fill(-123);
  for (unsigned j=0; j<n; ++j) {
    b[j]=b[2*n+j]=b[3*n+j]=1;
    b[n+j]=0x1.fffffcp-1f;
    d[j*n+j]=1;
  }
  host_leaf(nullptr,nullptr,nullptr); host_wrap(nullptr,nullptr,nullptr);
  std::fenv_t original{}, before{}, after{};
  check(std::fegetenv(&original)==0 && std::fesetround(FE_DOWNWARD)==0 &&
        std::feraiseexcept(FE_INEXACT)==0 && std::fegetenv(&before)==0);
  auto r=AVX2_ENTRY({a.data(),2,4,8}, {b.data(),4,n,b.size()}, {d.data(),n,n,d.size()},
      {prefix.data(),2,4,8,md::Access::read_write},
      {e.data()+1,2,n,2*n,md::Access::read_write}, 2,4,n,n);
  check(std::fegetenv(&after)==0 && !std::memcmp(&before,&after,sizeof(before)) &&
        std::fesetenv(&original)==0);
  check(called==2 && prefix==original_a && a==original_a);
  check(r.publication_count()==(available?2U:1U) && r.observation_count()==(available?2U:1U));
  auto first=r.observation(0);
  prefix.fill(888);
  check(first.valid() && first.rows()==2 && first.columns()==4 &&
        !std::memcmp(first.data(), original_a.data(), sizeof(original_a)));
  if (!available) {
    check(!r && r.error()==md::Error::candidate_unavailable && r.failed_frontier()==6 &&
          r.completed_frontier()==5 && r.completed_effect_frontier()==5);
    for (auto x:e) check(x==-123);
    return;
  }
  check(r && !r.failed_frontier() && r.completed_frontier()==10 && r.completed_effect_frontier()==9);
  auto last=r.observation(1);
  check(last.valid() && last.rows()==2 && last.columns()==n && e.front()==-123 && e.back()==-123);
  // Row 0: separate round of (1+2^-23)*(1-2^-23) gives 1; FMA
  // would leave -2^-46. Row 1: increasing K loses the small second term,
  // unlike reassociation. Right multiplication by identity preserves both.
  for (unsigned j=0; j<2*n; ++j) {
    const auto expected=std::bit_cast<std::uint32_t>(j<n ? 0.0f : 1.0f);
    check(std::bit_cast<std::uint32_t>(e[j+1])==expected);
    e[j+1]=-123;
    check(std::bit_cast<std::uint32_t>(last.data()[j])==expected);
  }
}
} // namespace avx_case
int main(int argc, char **argv) {
  try {
    avx_case::check(argc==2 && (!std::strcmp(argv[1],"available") || !std::strcmp(argv[1],"unavailable")));
    const bool available=!std::strcmp(argv[1],"available");
    avx_case::run(available);
#ifdef AVX2_REPORT_CHECK
    AVX2_REPORT_CHECK(available);
#endif
    std::printf("AVX2 source %s: 129 columns, ordered prefix and exact FP state\n", argv[1]);
    return 0;
  } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
