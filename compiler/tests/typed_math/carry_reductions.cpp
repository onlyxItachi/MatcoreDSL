// Ordinary host consumer: no generated objects or private entry points.
#include "carry_reductions.h"
#include "strict_oracle.h"
#include <algorithm>

using m::Shape;
enum class Fault { None, Contract, Publish };

static void run(Shape n, Shape k, Shape c, Shape t, const F &x, F w, Fault fault=Fault::None) {
  const bool mismatch=fault==Fault::Contract;
  const Shape wk=k+mismatch;
  need(x.size()==n*k*c && w.size()==t*wk,"oracle geometry");
  F p(n*c*t);
  float total=0, peak=0, raw=0;
  for (float a:x) raw=plus(raw,a);
  if (!mismatch) for (Shape i=0;i<n;++i) {
    float row=0, maxima=0;
    for (Shape j=0;j<t;++j) {
      float lane=0, high=-INFINITY;
      for (Shape h=0;h<c;++h) {
        float v=0;
        for (Shape l=0;l<k;++l) v=plus(v,times(x[(i*k+l)*c+h],w[j*k+l]));
        p[(i*c+h)*t+j]=v;
        lane=plus(lane,v);
        if (std::isnan(v) || v>high) high=v;
      }
      row=plus(row,lane);
      maxima=plus(maxima,high);
    }
    total=plus(total,row);
    peak=plus(peak,maxima);
  }

  // Published projection overlaps the input; Sum then overwrites its first
  // element. Both the original x and the observed projection must survive.
  F buf(3+std::max(x.size(),p.size()),-91);
  std::copy(x.begin(),x.end(),buf.begin());
  F expected=buf;
  float second=17, last=19;
  Signal a{buf.data(),{n,k,c},x.size()}, out{buf.data()+1,{n,c,t},p.size(),m::Access::read_write};
  Filters b{w.data(),{t,wk},w.size()};
  const Shape cap=fault==Fault::None;
  auto r=checked([&] {
    return pipeline(a,b,out,one(buf.data()+1),one(&second,cap),one(&last,cap),n,k,c,t,wk);
  });
  if (mismatch) {
    failed(r,3,m::Error::shape_mismatch,0,0,CONTRACT_LINE);
  } else {
    std::copy(p.begin(),p.end(),expected.begin()+1);
    expected[1]=total;
    auto first=r.observation(0);
    need(first.valid() && first.rank()==3 && first.extent(0)==n && first.extent(1)==c &&
         first.extent(2)==t && (p.empty() || first.data()),"wrong projection geometry");
    for (Shape i=0;i<p.size();++i) need(same(p[i],first.data()[i]),"contract");
    observed(r.observation(1),total);
    if (cap) {
      done(r,19,4);
      need(r.completed_effect_frontier()==18,"last effect");
      observed(r.observation(2),peak);
      observed(r.observation(3),raw);
    } else failed(r,14,m::Error::insufficient_capacity,10,2,PUBLISH_LINE);
  }
  need(same(cap?peak:17,second) && same(cap?raw:19,last),"late output or sticky failure");
  for (Shape i=0;i<buf.size();++i) need(same(expected[i],buf[i]),"overlap, guard or total");
}

int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE oracle");
  F a(5*17*3), w(7*17);
  for (unsigned i=0;i<a.size();++i) a[i]=(int(i%23)-9)/11.f;
  for (unsigned i=0;i<w.size();++i) w[i]=(int(i%31)-13)/7.f;
  run(5,17,3,7,a,w);
  run(5,17,3,7,a,w,Fault::Publish);
  run(0,2,3,2,{},F(6),Fault::Contract); // even an empty output needs equal K
  run(2,0,3,5,{},{});
  run(2,3,0,5,{},F(15));
  run(2,3,5,0,F(30),{});
  run(0,3,2,5,{},F(15));
  run(1,2,1,1,{-1,0x1.000002p0F},{1,0x1.fffffcp-1F}); // +0, not an FMA residual
  F order{0x1p24F,1,-0x1p24F};
  run(1,3,1,1,order,{1,1,1});
  run(1,1,3,1,order,{1});
  run(1,1,1,3,{1},order);
  run(3,1,1,1,order,{1});
  run(1,1,3,1,{-0.f,std::numeric_limits<float>::denorm_min(),INFINITY},{1});
  run(1,1,1,1,{0},{INFINITY});
  std::puts("carry oracle passed");
}
