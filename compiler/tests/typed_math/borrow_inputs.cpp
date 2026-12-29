#include "borrow_inputs.h"
#include "strict_oracle.h"
#include <cstring>

constexpr auto rw = m::Access::read_write;
using m::Error;

static void trace(const m::Result &result, Shape failure, Error error) {
  const Shape done = failure ? failure - 1 : 20;
  const Shape effect = done >= 19 ? 19 : done >= 18 ? 18 : done >= 17 ? 17 :
                       done >= 7 ? 7 : done >= 6 ? 6 : 0;
  need(result.ok() == !failure && result.error() == error &&
       result.failed_frontier() == failure && result.completed_frontier() == done &&
       result.completed_effect_frontier() == effect &&
       result.publication_count() == (done >= 6) + (done >= 17) + (done >= 18) &&
       result.observation_count() == (done >= 7) + (done >= 19), "effect prefix");
  if (failure)
    need(result.failure_location().file && result.failure_location().line == 7 + failure,
         "wrong failure site");
}

static void frame(Shape b, Shape k, Shape c, Shape failure = 0, Error error = Error::ok,
                  bool shifted = false) {
  const Shape n = b*c, t = failure == 3 ? k+1 : k, g = failure == 15 ? c+1 : c;
  F x(b*k*c), y(b*t*c,1.F), up(n), down(n), gain(g), cells(n+2);
  for (Shape i=0; i<x.size(); ++i) x[i] = float(int(i%9)-3);
  if (b && k==3 && c>=4) {
    // f32(-1 + f32((1+eps)*(1-eps))) = +0, unlike an FMA. The second
    // column distinguishes ordered from reversed sums. Preserve gradual
    // underflow in column three and the positive-zero seed in column four.
    x[0]=-1; x[c]=1+0x1p-23F; y[c]=1-0x1p-23F; x[2*c]=0;
    x[1]=0x1p27F; x[c+1]=-0x1p27F; x[2*c+1]=2;
    x[2]=0x1p-149F; x[c+2]=x[2*c+2]=0;
    x[3]=x[c+3]=x[2*c+3]=-0.F;
  }
  // No wider alignment or disjointness promise. Both read-only ranges
  // overlap with enough elements for wide loads and a non-multiple tail.
  alignas(64) float lanes[3*257+4]{};
  if (shifted) {
    need(b==1 && k==3 && t==k && c==257,"bad shift fixture");
    for (Shape i=0; i<x.size()+1; ++i) lanes[i+1] = float(int(i%29)-12)/8.F;
    for (Shape i=0; i<x.size(); ++i) {
      x[i]=lanes[i+1];
      y[i]=lanes[i+2];
    }
  }
  for (Shape i=0; i<n; ++i) {
    cells[i] = (i%2 ? -4.F : 4.F);
    up[i] = i==1 ? std::bit_cast<float>(0x7f812345u) : float(i+1);
    down[i] = i==2 ? -0.F : -float(i+1);
  }
  for (Shape i=0; i<g; ++i) gain[i] = i%2 ? 3.F : -1.F;
  cells[n]=cells[n+1]=-99.F;

  // Compute the frame independently in (batch, channel, sample) order.
  // Previous and Current start at the same address. Only Current sees the
  // shift by one float; Tags will overwrite part of the observed Frame.
  F expected = cells, integrated(n), tags(n), columns(c);
  if (!failure || failure>6) {
    for (Shape i=0; i<b; ++i) for (Shape j=0; j<c; ++j) {
      float a=0.F;
      for (Shape h=0; h<k; ++h) {
        const auto q = (i*k+h)*c+j;
        a = plus(a,times(x[q],y[q]));
      }
      expected[1+i*c+j] = integrated[i*c+j] = a;
    }
  }
  for (Shape i=0; i<n; ++i) {
    tags[i] = expected[i]>cells[i] ? up[i] : down[i];
    columns[i%c] = plus(columns[i%c],plus(expected[i],-cells[i]));
  }
  if (!failure) for (Shape i=0; i<n; ++i) expected[i+2] = tags[i];
  float score=-131.F;
  Matrix previous{cells.data(),{b,c},n}, current=previous;
  Matrix output{cells.data()+2,{b,c},n,rw};
  Cube samples{x.empty() ? nullptr : x.data(),{b,k,c},x.size()};
  Cube weights{y.empty() ? nullptr : y.data(),{b,t,c},y.size()};
  if (shifted) {
    samples.data=lanes+1;
    weights.data=lanes+2;
  }
  if (failure==1) samples.capacity_elements=0;
  if (failure==2) weights.data=nullptr;
  if (failure==8 && error==Error::shape_mismatch) ++current.extents[0];
  if (failure==8 && error==Error::invalid_view) current.access=static_cast<m::Access>(7);
  if (failure==6 || (failure==8 && error!=Error::invalid_view)) current.capacity_elements=0;
  // Competing early/late faults: a bad destination cannot preempt a read
  // or producer guard, nor cause a partial publication.
  if (failure) output.capacity_elements=0;
  auto result=checked([&] {
    return pipeline(samples,weights,previous,{cells.data()+1,{b,c},n,failure==6 ? m::Access::read_only : rw},current,
                    {up.data(),{b,c},n},{down.data(),{b,c},failure==10 ? 0 : n},
                    {gain.data(),{g},failure==13 ? 0 : g},one(&score,failure==17 ? 0 : 1),
                    output,b,k,c,t,g);
  });
  trace(result,failure,error);
  if (shifted)
    need(!std::memcmp(lanes+1,x.data(),x.size()*sizeof(float)) &&
         !std::memcmp(lanes+2,y.data(),y.size()*sizeof(float)) &&
         lanes[0]==0 && lanes[x.size()+2]==0 && lanes[x.size()+3]==0,"loan changed input");
  need(!std::memcmp(cells.data(),expected.data(),cells.size()*sizeof(float)), "frame/tag bits");
  need(same(score,(!failure || failure>17) ? inner(columns,gain) : -131.F), "scalar publication");
  for (auto &cell : cells) cell=0.F;
  for (Shape i=0; i<result.observation_count(); ++i) {
    const auto obs=result.observation(i);
    const auto &wanted=i ? tags : integrated;
    need(obs.valid() && obs.rank()==2 && obs.extent(0)==b && obs.extent(1)==c &&
         (!n || (obs.data() && !std::memcmp(obs.data(),wanted.data(),n*sizeof(float)))),
         "observation ownership, shape or bits");
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV),"oracle RNE");
  frame(2,3,4);
  frame(3,2,7);
  frame(1,3,257,0,Error::ok,true);
  frame(1,0,4);
  frame(0,3,4);
  frame(2,3,0);
  frame(2,3,4,1,Error::insufficient_capacity);
  frame(2,3,4,2,Error::invalid_view);
  frame(2,3,4,3,Error::shape_mismatch);
  frame(0,3,4,3,Error::shape_mismatch);
  frame(2,3,4,6,Error::access_denied);
  frame(2,3,4,8,Error::shape_mismatch);
  frame(2,3,4,8,Error::insufficient_capacity);
  frame(2,3,0,8,Error::invalid_view);
  frame(2,3,4,10,Error::insufficient_capacity);
  frame(2,3,4,13,Error::insufficient_capacity);
  frame(2,3,4,15,Error::shape_mismatch);
  frame(2,3,4,17,Error::insufficient_capacity);
  frame(2,3,4,18,Error::insufficient_capacity);

  // Overflow beats a competing descriptor mismatch, even after a zero
  // extent. Removing an empty axis can expose a too-large result at f4.
  for (Shape b : {0ULL,1ULL<<32}) {
    Shape c=b ? b : ~Shape(0);
    Cube empty{nullptr,{b,0,c},0};
    auto result=checked([&] {
      return pipeline(b ? empty : Cube{},empty,{},{},{},{},{},{},{},{},b,0,c,0,c);
    });
    trace(result,b ? 4 : 1,Error::extent_overflow);
  }
  std::puts("borrow input oracle passed");
}
