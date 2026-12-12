template<class Call> static void pure(Call call,unsigned pubLine) {
  const auto den=std::numeric_limits<float>::denorm_min(), inf=std::numeric_limits<float>::infinity();
  const float cases[][3]={{0x1.000002p0F,0x1.000002p0F,-0x1.000004p0F},
      {-0.0F,1.0F,-0.0F},{den,1.0F,den},{inf,0.0F,1.0F},{-inf,2.0F,0.0F}};
  for (const auto &v:cases) {
    const auto expected=plus(times(v[0],v[1]),v[2]);
    float guard[]={11,22,33};
    auto result=checked([&]{return call(v[0],v[1],v[2],one(guard+1));});
    done(result,6,1);
    need(guard[0]==11 && same(expected,guard[1]) && guard[2]==33,"scalar operation rounding or guard");
    guard[1]=799.0F; observed(result.observation(0),expected);
  }
  float sentinel=42.0F;
  auto r=checked([&]{return call(2,3,1,one(&sentinel,0));});
  failed(r,3,m::Error::insufficient_capacity,0,0,pubLine);
  need(sentinel==42.0F,"failed publication wrote through rank-zero view");
}
template<class Call> static void dots(Call call,unsigned dotLine) {
  const auto den=std::numeric_limits<float>::denorm_min(), inf=std::numeric_limits<float>::infinity();
  const F xs[]={{1.0e20F,-1.0e20F,3.0F},{-0x1.000004p0F,0x1.000002p0F},{},{den,den},{inf,0}};
  const F ys[]={{1,1,1},{1,0x1.000002p0F},{},{1,1},{0,inf}};
  for (unsigned i=0;i<5;++i) {
    F x=xs[i],y=ys[i];
    float out=63, a=i==2?1.0F:2.0F, b=i==2?0.0F:-0.0F;
    auto expected=plus(times(inner(x,y),a),b);
    auto r=checked([&]{return call(vec(x.data(),x.size(),x.size()),a,vec(y.data(),y.size(),y.size()),
                                  one(&out),b,x.size(),y.size());});
    done(r,8,1); need(same(expected,out),"DOT order/strict/empty result"); out=18; observed(r.observation(0),expected);
  }
  float x[]={3,4}, out=91;
  auto r=checked([&]{return call(vec(x,2,2),1,vec(x,1,2),one(&out,0),0,2,1);});
  failed(r,3,m::Error::shape_mismatch,0,0,dotLine);
  need(out==91,"early failed dot evaluated later publication");
}
template<class Call> static void mixed(Call call,unsigned lateLine,unsigned dotLine) {
  F a={2,1,-3,4,1,-2}, x={3,-2};
  for (unsigned fault: {0U,1U,2U}) {
    F shared={2,3,5,700}, t(shared.begin(),shared.begin()+3);
    F y; for (unsigned i=0;i!=3;++i) y.push_back(inner(F{a[2*i],a[2*i+1]},x));
    float first=plus(times(inner(y,t),-2),4), last=987;
    F late=t; late[1]=first; float expected=inner(late,t);
    m::Storage matrix{a.data(),3,2,a.size(),m::Access::read_only};
    unsigned n=fault==1 ? 2 : 3;
    auto r=checked([&]{return call(matrix,vec(x.data(),2,2),vec(shared.data(),3,3),-2,one(shared.data()+1),
                          vec(shared.data(),n,fault==2 ? 0 : n),4,one(&last),3,2,n);});
    need(shared[0]==2 && same(first,shared[1]) && shared[2]==5 && shared[3]==700,"publication clobbered neighbors");
    if (!fault) {
      done(r,14,2); need(same(expected,last),"late aliased read or immutable vector reused wrongly");
      last=700; observed(r.observation(1),expected);
    } else {
      failed(r,fault==1?11:10,fault==1?m::Error::shape_mismatch:m::Error::insufficient_capacity,
             9,1,fault==1?dotLine:lateLine);
      need(last==987,"later publication happened after failure");
    }
    shared[1]=100; observed(r.observation(0),first);
  }
}
