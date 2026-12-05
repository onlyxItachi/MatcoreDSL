#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>

#ifdef MDSLC_BENCH_PURE_PAIR
constexpr bool pure_pair = true;
#else
constexpr bool pure_pair = false;
#endif

#pragma STDC FP_CONTRACT OFF
namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("benchmark contract failed"); }
void pinned(unsigned cpu) {
  cpu_set_t affinity{};
  require(sched_getaffinity(0,sizeof(affinity),&affinity)==0 &&
          CPU_COUNT(&affinity)==1 && CPU_ISSET(cpu,&affinity) && sched_getcpu()==int(cpu));
}
std::uint64_t now(clockid_t clock) {
  timespec t{};
  require(clock_gettime(clock, &t) == 0 && t.tv_sec >= 0);
  return std::uint64_t(t.tv_sec) * 1000000000ULL + std::uint64_t(t.tv_nsec);
}
std::vector<float> multiply(const std::vector<float> &a, const std::vector<float> &b,
                           unsigned m, unsigned k, unsigned n) {
  std::vector<float> out(m*n);
  for (unsigned i=0; i<m; ++i) for (unsigned j=0; j<n; ++j) {
    float sum=0;
    for (unsigned l=0; l<k; ++l) {
      volatile float product=a[i*k+l]*b[l*n+j];
      volatile float rounded=sum+product;
      sum=rounded;
    }
    out[i*n+j]=sum;
  }
  return out;
}
md::Storage view(std::vector<float> &v, unsigned m, unsigned n) {
  return {v.data(), m, n, v.size(), md::Access::read_write};
}
void equal(const float *actual, const std::vector<float> &expected) {
  for (unsigned i=0; i<expected.size(); ++i)
    require(std::bit_cast<std::uint32_t>(actual[i]) == std::bit_cast<std::uint32_t>(expected[i]));
}
}
int main(int argc, char **argv) {
  try {
    require(argc == (pure_pair ? 4 : 3));
    const std::string token_field = pure_pair ? std::string(",\"launch_token\":\"") + argv[3] + "\"" : "";
    const unsigned cell=std::stoul(argv[1]), cpu=std::stoul(argv[2]);
    require(cell<2 && cpu<CPU_SETSIZE);
    pinned(cpu);
    const unsigned m=cell?33:2, k=cell?35:3, n=cell?37:4, p=cell?31:2;
    const unsigned calls=cell?256:8192;
    const unsigned prefix_columns = pure_pair ? k : n;
    std::vector<float> a(m*k), b(k*n), d(n*p), c(m*prefix_columns), e(m*p);
    for (unsigned i=0; i<a.size(); ++i) a[i]=float(int(i%7)-3)/8;
    for (unsigned i=0; i<b.size(); ++i) b[i]=float(int(i%5)-2)/8;
    for (unsigned i=0; i<d.size(); ++i) d[i]=float(int(i%11)-5)/8;
    const auto first=multiply(a,b,m,k,n), second=multiply(first,d,m,n,p);
    const auto saved_a = pure_pair ? a : std::vector<float>{};
    const auto &prefix = pure_pair ? saved_a : first;
    for (unsigned sample=0; sample<6; ++sample) {
      std::vector<md::Result> results;
      results.reserve(calls);
      pinned(cpu);
      rusage before{}, after{};
      require(getrusage(RUSAGE_THREAD,&before)==0);
      const auto thread_begin=now(CLOCK_THREAD_CPUTIME_ID), begin=now(CLOCK_MONOTONIC);
      for (unsigned repeat=0; repeat<calls; ++repeat)
        results.emplace_back(pipeline(view(a,m,k),view(b,k,n),view(c,m,prefix_columns),
            view(d,n,p),view(e,m,p),m,k,n,p));
      const auto end=now(CLOCK_MONOTONIC), thread_end=now(CLOCK_THREAD_CPUTIME_ID);
      require(getrusage(RUSAGE_THREAD,&after)==0);
      pinned(cpu);
      for (const auto &result : results) {
        require(result.ok() && result.failed_frontier()==0 && result.completed_frontier()==(pure_pair ? 10 : 11) &&
                result.completed_effect_frontier()==(pure_pair ? 9 : 10) && result.publication_count()==2 && result.observation_count()==2);
        const auto x=result.observation(0), y=result.observation(1);
        require(x.valid() && y.valid() && x.rows()==m && x.columns()==prefix_columns && y.rows()==m && y.columns()==p);
        equal(x.data(),prefix); equal(y.data(),second);
      }
      equal(c.data(),prefix); equal(e.data(),second);
      if (pure_pair) equal(a.data(),saved_a);
      std::printf("{\"sample\":%u,\"warmup\":%s,\"calls\":%u,\"verified_calls\":%u,\"cpu\":%u,\"wall_ns\":%llu,\"thread_ns\":%llu,\"voluntary\":%ld,\"involuntary\":%ld%s}\n",
          sample,sample==0?"true":"false",calls,calls,cpu,
          static_cast<unsigned long long>(end-begin),static_cast<unsigned long long>(thread_end-thread_begin),
          after.ru_nvcsw-before.ru_nvcsw,after.ru_nivcsw-before.ru_nivcsw,token_field.c_str());
    }
  } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
