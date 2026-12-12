// Model each source arithmetic operation separately with strict_oracle.h's volatile f32 oracle.
static float leftSum(const F &x) {
  float r=0.0F;
  for (float v:x) r=plus(r,v);
  return r;
}
static void vectorObservation(const m::Observation &o,const F &expected) {
  need(o.valid() && o.rank()==1 && o.extent(0)==expected.size(),"bad owning vector shape");
  for (std::size_t i=0;i<expected.size();++i) need(same(o.data()[i],expected[i]),"observation changed");
}
template<class C> static void chain(C call,unsigned scalarPub) {
  F a={2,1,-3,-1,4,2},b={3,2,1,-2,3,4},x={2,-1}; // 2x3 times 3x2
  for (unsigned fault: {0U,1U}) {
    const float bias=-2.5F,scale=-0.25F;
    F sq;
    for (unsigned i=0;i<2;++i) {
      F row;
      for (unsigned j=0;j<2;++j) row.push_back(inner(F(a.begin()+3*i,a.begin()+3*i+3),F{b[j],b[2+j],b[4+j]}));
      auto v=plus(inner(row,x),bias);
      sq.push_back(times(v,v));
    }
    const auto expected=times(leftSum(sq),scale);
    F target={-67,9,9,71}; float out=671;
    auto result=checked([&]{return call(m::Storage{a.data(),2,3,6,m::Access::read_only},
        m::Storage{b.data(),3,2,6,m::Access::read_only},vec(x.data(),2,2),bias,
        vec(target.data()+1,2,2),one(&out,!fault),scale,2,3,2);});
    need(target.front()==-67 && same(target[1],sq[0]) && same(target[2],sq[1]) && target.back()==71,
         "nonlinear source map did not publish the strict matrix/vector result");
    if (fault) { failed(result,12,m::Error::insufficient_capacity,9,1,scalarPub); need(out==671,"failed scalar write"); }
    else { done(result,14,2); need(same(out,expected),"incorrect strict matrix/vector/SSA composition");
      out=671; observed(result.observation(1),expected); }
    target[1]=341; vectorObservation(result.observation(0),sq);
  }
}
template<class C> static void aliasing(C call,unsigned firstMap,unsigned lateRead,unsigned secondMap) {
  for (unsigned fault: {0U,1U,2U,3U}) {
    F shared={2,-3,5,11,777},x(shared.begin(),shared.begin()+3),y={3,1,-4};
    F first; for(unsigned i=0;i!=3;++i) first.push_back(plus(x[i],y[i]));
    F late={first[1],first[2],11},last;
    for(unsigned i=0;i!=3;++i) last.push_back(times(times(x[i],late[i]),-0.5F));
    unsigned p=fault==1 ? 2 : 3, l=fault==3 ? 2 : 3;
    float out=123;
    auto r=checked([&]{return call(vec(shared.data(),3,3),vec(y.data(),p,p),vec(shared.data(),3,3),
                   vec(shared.data()+1,l,fault==2?0:l),-0.5F,one(&out),3,p,l);});
    need(shared[3]==11 && shared[4]==777,"map store outside view");
    if (fault==1) {
      failed(r,3,m::Error::shape_mismatch,0,0,firstMap);
      for(unsigned i=0;i!=3;++i) need(same(shared[i],x[i]),"early failure changed input");
    } else {
      if (fault) {
        failed(r,fault==2?6:7,fault==2?m::Error::insufficient_capacity:m::Error::shape_mismatch,
               5,1,fault==2?lateRead:secondMap);
        for(unsigned i=0;i!=3;++i) need(same(shared[i],first[i]),"lost successful prefix");
      } else {
        done(r,14,3);
        for(unsigned i=0;i!=3;++i) need(same(shared[i],last[i]),"lost immutable lhs or hoisted aliased late read");
        need(same(out,leftSum(last)),"wrong mapped reduction");
        out=77; observed(r.observation(2),leftSum(last)); vectorObservation(r.observation(1),last);
      }
      shared[1]=765; vectorObservation(r.observation(0),first);
    }
    if(fault) need(out==123,"later scalar publication escaped failure");
  }
}
template<class C> static void edgeMaps(C call) {
  const auto den=std::numeric_limits<float>::denorm_min(), inf=std::numeric_limits<float>::infinity();
  for (F x: {F{},F{den,-0.0F,inf,std::numeric_limits<float>::quiet_NaN()}}) {
    F y(x.size(),-0.0F),dst(x.size()),a,z;
    for (unsigned i=0;i<x.size();++i) {
      a.push_back(plus(x[i],y[i]));
      z.push_back(times(times(x[i],a[i]),-1.0F));
    }
    float scalar=647; const auto n=x.size();
    auto r=checked([&]{return call(vec(x.data(),n,n),vec(y.data(),n,n),vec(dst.data(),n,n),
                                  vec(dst.data(),n,n),-1.0F,one(&scalar),n,n,n);});
    done(r,14,3);
    vectorObservation(r.observation(0),a); vectorObservation(r.observation(1),z);
    need(same(scalar,leftSum(z)),"empty or IEEE map did not retain checked scalar reduction");
  }
}
template<class C> static void ordered(C call) {
  const auto den=std::numeric_limits<float>::denorm_min(), inf=std::numeric_limits<float>::infinity();
  for (F x: {F{1.0e20F,1,-1.0e20F,1},F{},F{-0.0F,-0.0F},F{den,den},F{inf,-inf},
             F{std::numeric_limits<float>::quiet_NaN()},F{1.0F,0x1p-24F,0x1p-24F}}) {
    const auto expected=leftSum(x); float out=22;
    auto r=checked([&]{return call(vec(x.data(),x.size(),x.size()),one(&out),x.size());});
    done(r,5,1); need(same(expected,out),"sum reassociated or lost +0/subnormal/NaN");
    out=5; observed(r.observation(0),expected);
  }
}
