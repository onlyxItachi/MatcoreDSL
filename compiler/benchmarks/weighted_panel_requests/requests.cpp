// Untimed, one installed shared region per process. See README.md.
#include "panel.h"
#include <algorithm>
#include <cfenv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string_view>
#include <vector>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

namespace {
constexpr unsigned limit = 48;
enum Stage { inside, result, retained };
struct Request {
  void *live;
  std::size_t bytes;
  unsigned freedAfter;
  Stage freedIn;
};
struct Log {
  Request events[limit]{};
  unsigned count = 0, inject = 0;
  Stage stage = inside;
};
thread_local constinit Log *active = nullptr;

void *acquire(std::size_t bytes) {
  auto *log = active;
  if (log && log->stage != inside) log = nullptr;
  if (log) {
    if (log->count == limit) std::_Exit(EXIT_FAILURE);
    log->events[log->count++].bytes = bytes;
    if (log->count == log->inject) throw std::bad_alloc{};
  }
  void *p = std::malloc(bytes ? bytes : 1);
  if (!p) throw std::bad_alloc{};
  if (log) log->events[log->count-1].live = p;
  return p;
}

void release(void *p) noexcept {
  if (p && active) {
    for (unsigned i = 0; i < active->count; ++i) {
      auto &entry = active->events[i];
      if (entry.live == p) {
        entry.live = nullptr; // Never compare a saved address after free.
        entry.freedAfter = active->count;
        entry.freedIn = active->stage;
        break;
      }
    }
  }
  std::free(p);
}
} // namespace

void *operator new(std::size_t bytes) { return acquire(bytes); }
void *operator new[](std::size_t bytes) { return acquire(bytes); }
void operator delete(void *p) noexcept { release(p); }
void operator delete[](void *p) noexcept { release(p); }
void operator delete(void *p, std::size_t) noexcept { release(p); }
void operator delete[](void *p, std::size_t) noexcept { release(p); }

namespace {
void require(bool good, const char *what, unsigned index = 0) {
  if (!good) {
    std::fprintf(stderr, "FAIL %s (index=%u)\n", what, index);
    std::_Exit(EXIT_FAILURE);
  }
}
struct Dims {
  Shape a, b, r, c, d;
  Shape panel() const { return a*b*r*c*d; }
  Shape weights() const { return b*r*c; }
  Shape energy() const { return a*b*c*d; }
};

// A falsifiable forecast for the scalar Linux LP64 installation, NOT an API
// contract. Each owner: 64 B control + rank suffix + optional f32 payload.
struct Forecast {
  struct Item { unsigned frontier, last; std::size_t bytes; bool payload; };
  Item items[limit]{};
  unsigned count = 0;
  bool retire;

  Forecast(Dims shape, std::string_view mode, bool early) : retire(early) {
    const bool none = mode == "none", chain = mode.starts_with("chain");
    const bool loan = mode.ends_with("-loan");
    auto owner = [&](unsigned f, unsigned last, unsigned rank, Shape n) {
      items[count++] = {f, last, 64, false};
      items[count++] = {f, last, (rank-2)*8, false};
      if (n) items[count++] = {f, last, n*sizeof(float), true};
    };
    const auto n = shape.panel();
    if (!loan) {
      unsigned last = none ? 4 : chain ? 5 : 9;
      owner(1, last, 5, n);
      owner(2, last, 5, n);
    }
    owner(3, none ? 6 : 9, 3, shape.weights());
    if (none) owner(4, 5, 5, n);
    if (none || chain) owner(5, none ? 7 : 9, 5, n);
    if (none) {
      owner(6, 7, 5, n);
      owner(7, 8, 5, n);
      owner(8, 9, 5, n);
    }
    owner(9, 12, 4, shape.energy());
    owner(11, 14, 4, shape.energy());
    items[count++] = {11, 14, 32, false}; // observation block
    items[count++] = {11, 14, 16, false}; // first entry
  }

  unsigned through(unsigned f) const {
    unsigned i = 0;
    while (i < count && items[i].frontier <= f) ++i;
    return i;
  }
  void check(const Log &log, unsigned failure) const {
    unsigned expected = log.inject ? log.inject : failure ? through(failure-1) : count;
    if (log.count != expected)
      std::fprintf(stderr,"f%u requests got=%u expected=%u\n",failure,log.count,expected);
    require(log.count == expected, "request count", log.count);
    for (unsigned i = 0; i < expected; ++i) {
      auto &got = log.events[i];
      auto want = items[i];
      if (got.bytes != want.bytes)
        std::fprintf(stderr,"f%u request got=%zu expected=%zu\n",want.frontier,got.bytes,want.bytes);
      require(got.bytes == want.bytes, "unexpected request size", i+1);
      require(!got.live, "still live after owner release", i+1);
      if (i+1 == log.inject) {
        require(!got.freedAfter, "failed request freed", i+1);
        continue;
      }
      require(got.freedAfter >= i+1, "missing delete", i+1);
      // A failed vector entry at the last request leaves an empty
      // observation block with Result, never a retained observation.
      if (failure && failure <= 11) {
        const auto partial = log.inject == count && i+2 == count;
        require(got.freedIn == (partial ? result : inside), "failure lifetime", i+1);
      }
      if (!failure || failure == 13) {
        require(got.freedIn == (want.frontier == 11 ? retained : inside),
                "incorrect owner lifetime", i+1);
        require(got.freedAfter == (retire ? through(want.last) : count),
                "incorrect release interval", i+1);
      }
    }
  }
};

// Report peak bytes by replaying overlap at each successful request.
void report(Dims shape, const Forecast &plan, const Log &log) {
  std::size_t bytes = 0, peak = 0, payload = 0, payloadPeak = 0, kept = 0;
  unsigned panel = 0, weight = 0, energy = 0;
  std::printf("shape=%llux%llux%llux%llux%llu trace=", shape.a,shape.b,shape.r,shape.c,shape.d);
  for (unsigned i = 0; i < log.count; ++i) {
    const auto &event = log.events[i];
    std::printf("%s%zu@%u", i ? "," : "", event.bytes, event.freedAfter);
    bytes += event.bytes;
    if (event.freedIn == retained) kept += event.bytes;
    if (plan.items[i].payload) {
      payload += event.bytes;
      if (plan.items[i].frontier == 3) ++weight;
      else if (plan.items[i].frontier >= 9) ++energy;
      else ++panel;
    }
    std::size_t live = 0, floats = 0;
    for (unsigned j = 0; j <= i; ++j) {
      if (log.events[j].freedAfter < i+1) continue;
      live += log.events[j].bytes;
      if (plan.items[j].payload) floats += log.events[j].bytes;
    }
    peak = std::max(peak, live);
    payloadPeak = std::max(payloadPeak, floats);
  }
  std::printf(" requests=%u bytes=%zu peak=%zu retained=%zu panel=%u weight=%u"
              " energy=%u payload=%zu payload_peak=%zu\n", log.count,bytes,peak,
              kept,panel,weight,energy,payload,payloadPeak);
}

using Floats = std::vector<float>;
constexpr float mark = -100001.F;
struct Fixture {
  Dims shape;
  Floats x, y, w, energy;
  float scale = -0.69137F, total = 0;
  explicit Fixture(Dims s, bool cancel = false)
      : shape(s), x(s.panel()+2,mark), y(x), w(s.weights()+2,mark), energy(s.energy()) {
    if (cancel) scale = 1;
    for (Shape i = 1; i <= s.panel(); ++i) {
      x[i] = cancel ? 1 : float(int((13*i)%109)-47) / 31;
      y[i] = cancel ? 0 : float(int((23*i)%73)-29) / 27;
    }
    for (Shape i = 1; i <= s.weights(); ++i)
      w[i] = float(int((37*i)%97)-50) / 13;
    if (cancel) {
      require(s.r == 3, "cancellation needs exactly three terms");
      constexpr float weights[] = {0x1p24F, 1.F, -0x1p24F};
      for (Shape i = 0; i < s.weights(); ++i) w[i+1] = weights[i/s.c%3];
    }
    // Walk [A,B,R,C,D] flat; scatter each term to its [A,B,C,D]
    // accumulator. Force binary32 rounding at every operation.
    for (Shape i = 0; i < s.panel(); ++i) {
      Shape row = i / (s.c*s.d);
      Shape j = row / s.r * (s.c*s.d) + i % (s.c*s.d);
      Shape k = (i/s.d) % s.weights();
      volatile float delta = x[i+1] - y[i+1];
      volatile float square = delta * delta;
      volatile float weighted = square * w[k+1];
      volatile float scaled = weighted * scale;
      energy[j] = energy[j] + scaled;
    }
    for (float value : energy) total = total + value;
    if (cancel) require(total == 0, "increasing-axis cancellation");
  }
};

void same(const Floats &actual, const Floats &want) {
  require(!std::memcmp(actual.data(),want.data(),want.size()*sizeof(float)), "buffer or guard bits");
}

void status(const m::Result &r, unsigned f, m::Error code) {
  unsigned done = f ? f-1 : 14;
  require(r.ok() == !f && r.error() == code && r.failed_frontier() == f &&
          r.completed_frontier() == done && r.publication_count() == Shape(done >= 10) + (done >= 13) &&
          r.observation_count() == (done >= 11) && r.completed_effect_frontier() ==
          (done >= 13 ? 13 : done >= 11 ? 11 : done >= 10 ? 10 : 0), "status/prefix", f);
  const auto loc = r.failure_location();
  const std::string_view file = loc.file ? loc.file : "";
  constexpr unsigned columns[] = {0,14,14,12,16,17,15,19,17,17,3,3,14,3,10};
  if (f)
    require((file == "panel.mdsl" || file.ends_with("/panel.mdsl")) &&
            loc.line == f+6 && loc.column == columns[f], "source site", f);
  else
    require(file.empty() && !loc.line && !loc.column, "success has a failure location");
}

void exercise(const Fixture &input, const Forecast &plan, unsigned fault = 0,
              unsigned inject = 0, bool alias = false, bool print = false) {
  const auto [a,b,r,c,d] = input.shape;
  Shape n = input.shape.panel(), nw = input.shape.weights(), ne = input.shape.energy();
  unsigned f = inject ? plan.items[inject-1].frontier : fault;
  m::Error code = inject ? m::Error::allocation_failure :
                  fault == 10 || fault == 13 ? m::Error::access_denied :
                  fault ? m::Error::insufficient_capacity : m::Error::ok;
  Floats x = input.x, y = input.y, w = input.w, out(ne+2,mark), scalar(3,mark);
  Floats wantX = x, wantOut = out, wantScalar = scalar;
  if (alias) require(ne > 2 && n > ne+1, "alias footprint");
  float *data = alias ? x.data()+2 : out.data()+1;
  float *slot = alias ? data+1 : scalar.data()+1;
  float *expected = alias ? wantX.data()+2 : wantOut.data()+1;
  if (!f || f > 10) std::copy(input.energy.begin(),input.energy.end(),expected);
  if (!f) *(alias ? expected+1 : wantScalar.data()+1) = input.total;
  constexpr auto ro = m::Access::read_only, rw = m::Access::read_write;
  Log log;
  log.inject = inject;
  {
    m::Observation hold;
    {
      active = &log;
      const auto result = panel_energy(
          {x.data()+1,{a,b,r,c,d},fault == 1 ? 0 : n},
          {y.data()+1,{a,b,r,c,d},fault == 1 || fault == 2 ? 0 : n},
          {w.data()+1,{b,r,c},fault == 3 ? 0 : nw}, input.scale,
          {data,{a,b,c,d},ne,fault && fault <= 10 ? ro : rw},
          {slot,1,fault ? ro : rw}, a,b,r,c,d);
      log.stage = Stage::result;
      status(result, f, code);
      same(x,wantX);
      same(y,input.y);
      same(w,input.w);
      same(out,wantOut);
      same(scalar,wantScalar);
      if (!f || f > 11) hold = result.observation(0);
    }
    log.stage = retained;
    std::fill_n(data,ne,mark);
    if (!f || f > 11) {
      require(hold.valid() && hold.rank() == 4 && hold.extent(0) == a && hold.extent(1) == b &&
              hold.extent(2) == c && hold.extent(3) == d, "observation dimensions");
      if (ne) require(hold.data() && !std::memcmp(hold.data(),input.energy.data(),ne*sizeof(float)),
                      "owning observation bits");
    }
  }
  active = nullptr;
  plan.check(log,f);
  if (print) report(input.shape,plan,log);
}

void checkOverflow() {
  // Removing an empty R exposes a nonrepresentable energy footprint. The
  // denied f10/f13 descriptors must not mask f9. No caller payload is read.
  constexpr Shape a = 1ULL << 61;
  Panel x{nullptr,{a,1,0,1,1},0};
  auto result = panel_energy(x,x,{nullptr,{1,0,1},0},1,{}, {},a,1,0,1,1);
  status(result,9,m::Error::extent_overflow);
}
} // namespace

int main(int argc, char **argv) {
  using namespace std::literals;
  std::setbuf(stdout,nullptr);
  require(argc == 2 || (argc == 3 && argv[2] == "--retire-temporaries"sv),
          "usage: probe none|(chain|bridge)[-ordered|-loan] [--retire-temporaries]");
  std::string_view mode = argv[1];
  require(mode == "none" || mode == "chain" || mode == "bridge" ||
          mode == "chain-ordered" || mode == "bridge-ordered" ||
          mode == "chain-loan" || mode == "bridge-loan", "unknown mode");
  require(std::fesetenv(FE_DFL_ENV) == 0, "default FP environment");
  const bool retire = argc == 3;
  std::printf("mode=%s retire=%d\n", argv[1], retire);
  constexpr Dims small{2,3,5,4,7};
  Fixture input(small);
  Forecast plan(small,mode,retire);
  exercise(input,plan,0,0,false,true);
  exercise(input,plan,0,0,true);
  for (unsigned f : {1u,2u,3u,10u,13u}) exercise(input,plan,f);
  for (unsigned slot = 1; slot <= plan.count; ++slot) exercise(input,plan,0,slot);
  exercise(input,plan,13,0,true);
  for (unsigned slot = 1; slot <= plan.count; ++slot)
    if (plan.items[slot-1].frontier == 11) exercise(input,plan,0,slot,true);
  for (Dims shape : {Dims{2,3,79,5,37}, Dims{2,3,0,4,7}, Dims{2,3,5,4,0}, Dims{2,3,3,4,7}})
    exercise(Fixture(shape,shape.r == 3), Forecast(shape,mode,retire),0,0,false,true);
  checkOverflow();
  std::printf("PASS mode=%s retire=%d injected=%u\n",argv[1],retire,plan.count);
}
