#include "bridge.h"
#include "strict_oracle.h"
#include <algorithm>
#include <string_view>

// The destination starts inside X. Late starts one element earlier and
// Shifted one later: the late read must see the first publication and be
// snapshotted before the second one, which overwrites the first destination.
static void run(Shape b, Shape t, Shape d, unsigned fault = 0, bool cancellation = false) {
  const Shape ty = t - (fault == 4), tw = t - (fault == 4 || fault == 6);
  const Shape n = b*t*d, len = b*d;
  const float gain = cancellation ? 1.F : -0.37F;
  constexpr float guard = -10101.F;
  F data(std::max(n,len)+5,guard), y(n+2,guard), bias(t*d+2,guard);
  for (Shape i = 0; i < n; ++i) {
    data[i+1] = cancellation ? 0.F : float(int(i*11%29)-16)/5.F;
    y[i+1] = cancellation ? 1.F : float(i*3%17+1)/7.F;
  }
  for (Shape i = 0; i < t*d; ++i)
    bias[i+1] = float(int(i*7%23)-9)/11.F;
  if (cancellation) {
    // Forward: (2^24 + 1) - 2^24 == 0. Reverse: (-2^24 + 1) + 2^24 == 1.
    need(t == 3 && d == 1,"cancellation dimensions");
    bias[1] = -0x1p24F;
    bias[2] = -1.F;
    bias[3] = 0x1p24F;
  }
  const F oldY = y, oldBias = bias;
  F expected = data, folded(len), late(len);
  if (!fault || fault > 10) {
    // Output-major gather, strict binary32 rounding at every operation.
    for (Shape out = 0; out < len; ++out) {
      float sum = 0.F;
      for (Shape step = 0; step < t; ++step) {
        const Shape j = step*d + out%d;
        const Shape i = (out/d)*t*d + j;
        volatile float ratio = data[i+1] / y[i+1];
        volatile float gap = plus(ratio,ratio) - bias[j+1];
        sum = plus(sum,times(gap,gain));
      }
      if (cancellation) need(same(sum,0.F),"increasing fold order control");
      folded[out] = expected[out+2] = sum;
    }
    if (!fault) {
      std::copy_n(expected.begin()+1,len,late.begin());
      std::copy(late.begin(),late.end(),expected.begin()+3);
    }
  }
  constexpr auto rw = m::Access::read_write, ro = m::Access::read_only;
  const auto check = [](const F &values, const F &want) {
    for (Shape i = 0; i < want.size(); ++i)
      need(same(values[i],want[i]),"publication, input or guard bits");
  };
  m::Observation first, second;
  {
    float *p = data.data()+1;
    // Competing faults: both output descriptors are denied before f11;
    // f4 also competes with a mismatched broadcast at f6.
    auto result = checked([&] {
      return pipeline({p,{b,t,d},fault == 1 ? 0 : n},
                      {y.data()+1,{b,ty,d},fault == 2 ? 0 : n},
                      {bias.data()+1,{tw,d},fault == 3 ? 0 : t*d},gain,
                      {p+1,{b,d},len,fault && fault <= 10 ? ro : rw},
                      {p,{b,d},fault == 12 ? 0 : len},
                      {p+2,{b,d},len,fault ? ro : rw},b,t,d,ty,tw);
    });
    if (fault) {
      const auto error = fault == 4 || fault == 6 ? m::Error::shape_mismatch
                         : fault == 10 || fault == 13 ? m::Error::access_denied
                         : m::Error::insufficient_capacity;
      failed(result,fault,error,fault > 10 ? 11 : 0,fault > 10 ? 1 : 0,fault+5);
      const auto loc = result.failure_location();
      constexpr unsigned columns[] = {0,12,12,12,16,0,15,0,0,0,3,0,18,3};
      need(std::string_view(loc.file).ends_with("bridge.mdsl") &&
           loc.column == columns[fault],"wrong physical source location");
    } else {
      done(result,15,2);
      need(result.completed_effect_frontier() == 14,"last observation");
      second = result.observation(1);
    }
    if (!fault || fault > 10) first = result.observation(0);
    check(data,expected);
    check(y,oldY);
    check(bias,oldBias);
    std::fill(data.begin(),data.end(),guard);
  }
  const auto snapshot = [&](const m::Observation &o, const F &want) {
    need(o.valid() && o.rank() == 2 && o.extent(0) == b && o.extent(1) == d,
         "wrong snapshot dimensions");
    for (Shape i = 0; i < len; ++i)
      need(o.data() && same(o.data()[i],want[i]),"lost snapshot after overwrite");
  };
  if (!fault || fault > 10) snapshot(first,folded);
  if (!fault) snapshot(second,late);
}

int main() {
  need(std::fesetenv(FE_DFL_ENV) == 0,"oracle rounding");
  run(2,5,7);
  run(3,3,1,0,true);
  run(2,0,3);
  run(2,5,0);
  run(2,5,0,6); // Even an empty projection must check its aligned axes.
  run(2,5,0,10);
  for (unsigned f : {1,2,3,4,6,10,12,13}) run(2,5,7,f);
  std::puts("broadcast bridge oracle passed");
}
