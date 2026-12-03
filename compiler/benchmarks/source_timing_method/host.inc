// P6 Linux native host. Prepends the frozen ordinary C++ region and P1 oracles.
[[gnu::noinline]] std::uint64_t wall_now() {
  timespec t{};
  if(clock_gettime(CLOCK_MONOTONIC,&t)!=0) throw std::runtime_error("monotonic clock unavailable");
  if(t.tv_sec<0 || t.tv_nsec<0 || t.tv_nsec>=1'000'000'000L ||
     std::uint64_t(t.tv_sec)>(UINT64_MAX-std::uint64_t(t.tv_nsec))/1'000'000'000ULL)
    throw std::runtime_error("monotonic tick outside unsigned nanosecond envelope");
  return std::uint64_t(t.tv_sec)*1'000'000'000ULL+std::uint64_t(t.tv_nsec);
}
std::uint64_t resolution() {
  timespec t{};
  if(clock_getres(CLOCK_MONOTONIC,&t)!=0 || t.tv_sec!=0 || t.tv_nsec<1 || t.tv_nsec>1000)
    throw std::runtime_error("monotonic resolution outside closed envelope");
  return t.tv_nsec;
}
struct Placement { unsigned tasks; int cpu; std::vector<int> mask; };
Placement place(int cpu) {
  Placement p{task_count(),sched_getcpu(),affinity()};
  check(p.tasks==1 && p.cpu==cpu && p.mask==std::vector<int>{cpu},"placement/task guard");
  return p;
}
struct Usage { rusage thread,process; };
Usage usage() {
  Usage u{};
  check(!getrusage(RUSAGE_THREAD,&u.thread) && !getrusage(RUSAGE_SELF,&u.process),"usage diagnostic unavailable");
  return u;
}
[[gnu::noinline]] void p6_aggregate(Data &data,int cpu,unsigned cell,bool warm,unsigned ordinal) {
  auto c=data.c;
  std::vector<md::Result> results;
  results.reserve(c.repetitions);
  const auto before=place(cpu); const auto u0=usage(); const auto t0=thread_ns();
  const auto begin=wall_now();
  for(unsigned r=0;r<c.repetitions;++r) results.emplace_back(data.call(r%sequence_count));
  const auto end=wall_now();
  const auto t1=thread_ns(); const auto u1=usage(); const auto after=place(cpu);
  std::uint64_t hash=0xcbf29ce484222325ULL;
  for(unsigned r=0;r<c.repetitions;++r) {
    inspect(results[r],c.m,c.n,data.expected[r%sequence_count]);
    const auto observed=results[r].observation(0);
    for(std::size_t p=0;p<data.expected[r%sequence_count].size();++p) {
      const auto word=bits(observed.data()[p]);
      for(unsigned shift=0;shift<32;shift+=8) hash=(hash^((word>>shift)&255))*0x100000001b3ULL;
    }
  }
  const auto &last=data.expected[(c.repetitions-1)%sequence_count];
  for(std::size_t p=0;p<last.size();++p) check(bits(data.output[p+1])==last[p],"final publication mismatch");
  data.immutable();
  std::cout<<"{\"event\":"<<quoted(warm?"warmup":"sample")<<",\"ordinal\":"<<ordinal
    <<",\"pid\":"<<getpid()<<",\"cell\":"<<cell<<",\"m\":"<<c.m<<",\"k\":"<<c.k<<",\"n\":"<<c.n
    <<",\"calls\":"<<results.size()<<",\"verified_calls\":"<<results.size()<<",\"verified_elements\":"<<results.size()*c.m*c.n
    <<",\"output_hash\":"<<hash<<",\"payload_bytes\":"<<live_bound(c)<<",\"retained_output_bytes\":"<<results.size()*c.m*c.n*4
    <<",\"begin_ns\":"<<begin<<",\"end_ns\":"<<end<<",\"wall_ns\":"<<end-begin<<",\"thread_cpu_ns\":"<<t1-t0
    <<",\"voluntary\":"<<u1.thread.ru_nvcsw-u0.thread.ru_nvcsw<<",\"involuntary\":"<<u1.thread.ru_nivcsw-u0.thread.ru_nivcsw
    <<",\"rss_before\":"<<std::uint64_t(u0.process.ru_maxrss)*1024<<",\"rss_after\":"<<std::uint64_t(u1.process.ru_maxrss)*1024
    <<",\"tasks_before\":"<<before.tasks<<",\"tasks_after\":"<<after.tasks<<",\"cpu_before\":"<<before.cpu
    <<",\"cpu_after\":"<<after.cpu<<",\"affinity_before\":"<<json_array(before.mask)<<",\"affinity_after\":"<<json_array(after.mask)
    <<"}"<<std::endl;
  // Retire retained Results after timer, verification and receipt.
}
} // namespace
int main(int argc,char **argv) {
  try {
    if(argc==2 && std::string_view(argv[1])=="--preflight") {
      const auto loaded=modules(); const auto prior=checks; verify_controls(); const auto count=checks-prior;
      std::vector<int> actual;
      for(const unsigned k: {35U,139U,140U}) {
        Data data({33,k,37,4});
        for(unsigned s=0;s<4;++s) {
          auto result=data.call(s); inspect(result,33,37,data.expected[s]);
          actual.push_back(static_cast<int>(result.observation(0).data()[s?0:37]));
        }
        data.immutable();
      }
      check(modules()==loaded,"preflight module drift");
      std::cout<<"{\"event\":\"preflight\",\"checks\":"<<count<<",\"result_size\":"<<sizeof(md::Result)
               <<",\"witnesses\":"<<json_array(actual)
               <<",\"modules\":"<<module_json(loaded)<<"}"<<std::endl; return 0;
    }
    const bool verify=argc==2 && std::string_view(argv[1])=="--verify-only";
    if(!verify && (argc!=5 || std::string_view(argv[1])!="--measure" || std::string_view(argv[3])!="--cpu"))
      throw std::invalid_argument("unplanned invocation");
    const unsigned cell=verify?0:number(argv[2]); const int cpu=2;
    check(cell<matrix.size() && (verify || number(argv[4])==unsigned(cpu)),"not the fixed cell or CPU");
    const auto before=place(cpu); const auto loaded=modules(); const auto res=resolution();
    check(sizeof(md::Result)<=1024,"unsupported Result size");
    std::cout<<"{\"event\":\"start\",\"schema\":\"p6.native.v1\",\"pid\":"<<getpid()<<",\"cpu\":"<<cpu
      <<",\"tasks\":"<<before.tasks<<",\"affinity\":"<<json_array(before.mask)<<",\"cell\":"<<(verify?"null":std::to_string(cell))
      <<",\"scope\":"<<quoted(scope)<<",\"clock\":\"CLOCK_MONOTONIC\",\"resolution_ns\":"<<res<<",\"seed\":"<<seed
      <<",\"result_size\":"<<sizeof(md::Result)<<",\"modules\":"<<module_json(loaded)<<"}"<<std::endl;
    std::uint64_t control_checks=0;
    if(verify) {
      const auto prior=checks; verify_controls(); control_checks=checks-prior;
      const timespec request{0,20'000'000};
      const auto begin=wall_now(); errno=0; const int rc=nanosleep(&request,nullptr);
      const int error=rc?errno:0; const auto end=wall_now();
      std::cout<<"{\"event\":\"probe\",\"pid\":"<<getpid()<<",\"begin_ns\":"<<begin<<",\"end_ns\":"<<end
        <<",\"wall_ns\":"<<end-begin<<",\"requested_ns\":20000000,\"sleep_rc\":"<<rc<<",\"sleep_errno\":"<<error<<"}"<<std::endl;
      if(rc!=0) return 78;
    } else {
      Data data(matrix[cell]);
      p6_aggregate(data,cpu,cell,true,0);
      for(unsigned i=0;i<5;++i) p6_aggregate(data,cpu,cell,false,i);
    }
    const auto after=place(cpu); const auto done=modules(); check(loaded==done,"module inventory changed");
    std::cout<<"{\"event\":\"end\",\"pid\":"<<getpid()<<",\"cpu\":"<<cpu<<",\"tasks\":"<<after.tasks
             <<",\"affinity\":"<<json_array(after.mask)<<",\"modules\":"<<module_json(done);
    if(verify) {
      std::cout<<",\"checks\":"<<control_checks<<",\"controls\":[";
      for(unsigned i=0;i<control_names.size();++i) { if(i) std::cout<<','; std::cout<<quoted(control_names[i]); }
      std::cout<<']';
    }
    std::cout<<"}"<<std::endl; return 0;
  } catch(const std::exception &e) {
    std::cout<<"{\"event\":\"failure\",\"reason\":"<<quoted(e.what())<<"}"<<std::endl; return 1;
  }
}
