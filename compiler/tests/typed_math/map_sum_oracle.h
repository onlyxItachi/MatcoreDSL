// Appended to map_sum.mdsl after strict_oracle.h. Never use an MDSL
// expression as the numerical oracle for another implementation.
static void exercise(m::Shape b, m::Shape r, m::Shape k, m::Shape s, bool shortDot,
                     bool specials=false) {
  using m::Shape;
  const Shape n=b*r*k, ny=b*s*k;
  const auto rw=m::Access::read_write;
  constexpr float untouched=-333.F;
  F x(n+2,untouched), y((ny>n?ny:n)+2,untouched);
  for (Shape i=0;i<n;++i) x[i]=float(int(i%11)-4)*0.25F+0.125F;
  for (Shape i=0;i<ny;++i) y[i]=float(int(i%13)-8)*0.125F;
  if (n==1 && ny==1) {
    // A lone -0 product must still add the +0 seed. No later
    // addend can hide flushing the smallest subnormal to zero.
    x[0]=specials ? 0x1p-149F : -0.F;
    y[0]=1.F;
  }
  if (n==2 && ny==2) {
    // Unfused returns +0. Contracting the second product with the
    // previous addend would produce a nonzero negative result.
    x[0]=1; y[0]=-1; x[1]=1+0x1p-23F; y[1]=1-0x1p-23F;
  }
  // Detect reversed axes and a permuted full reduction, not just
  // non-contraction. Use exactly representable terms and ties at 2^24.
  if (b==1 && r==3 && k==1) {
    x[0]=0x1p27F; x[1]=-0x1p27F; x[2]=2.F;
    y[0]=y[1]=y[2]=1.F; // d, total, dot = 1, 3, 2; all reverse to +0
  }
  if (b==1 && r==1 && k==3) {
    x[0]=4096.F; x[1]=x[2]=1.F; // e = 2^24, not 2^24+2
  }
  if (b==1 && r==2 && k==2) {
    x[0]=0x1p27F; x[1]=-0x1p27F; x[2]=2.F; x[3]=0.F;
    y[0]=y[1]=y[2]=y[3]=1.F; // dot = 2 row-major, 0 column-major
  }
  if (b==3 && r==1 && k==1) {
    x[0]=x[1]=x[2]=1.F;
    y[0]=0x1p27F; y[1]=-0x1p27F; y[2]=2.F; // q = 2, not 0
  }
  if (specials && n>=6 && ny>=6) {
    x[0]=-0.F; x[1]=0x1p-149F; x[2]=1.F; x[3]=0.F; x[4]=INFINITY; x[5]=-INFINITY;
    y[0]=2.F; y[1]=-0.F; y[2]=NAN; y[3]=0.F; y[4]=1.F; y[5]=0x1p-149F;
  }

  F middle(b*k+2,untouched), first(r*k+2,untouched), last(b*r+2,untouched);
  float total=untouched, dot=untouched;
  auto original=y;
  auto result=checked([&] {
    return pipeline({x.data(),{b,r,k},n}, {y.data(),{b,s,k},ny},
                    {y.data()+1,{b,r,k},n,rw}, // overwrite almost the entire read
                    {middle.data()+1,{b,k},b*k,rw},
                    {first.data()+1,{r,k},r*k,rw},
                    {last.data()+1,{b,r},b*r,rw},
                    one(&total),one(&dot,shortDot ? 0 : 1),b,r,k,s);
  });
  for (Shape i=0;i<n;++i) need(same(y[i+1],x[i]),"early overlapping publication");
  need(same(y[0],original[0]) && same(y[n+1],original[n+1]),"early canary");
  if (s!=r) {
    need(!result && result.failed_frontier()==4 && result.completed_frontier()==3 &&
         result.completed_effect_frontier()==3 && result.error()==m::Error::shape_mismatch &&
         result.publication_count()==1 && !result.observation_count() &&
         result.failure_location().line==mapLine,"mismatched map did not fail at its own site");
    for (const F *v : {&middle,&first,&last})
      for (float x : *v) need(x==untouched,"published after map failure");
    need(total==untouched && dot==untouched,"published scalar after map failure");
    return;
  }
  if (shortDot) {
    need(!result && result.failed_frontier()==19 && result.completed_frontier()==18 &&
         result.completed_effect_frontier()==16 && result.error()==m::Error::insufficient_capacity &&
         result.failure_location().line==dotLine && dot==untouched,"late short destination");
  } else {
    need(result.ok() && result.completed_frontier()==20 && !result.failed_frontier(),"completion");
  }
  need(result.publication_count()==(shortDot?5:6) && result.observation_count()==1,"effects");
  const auto observed=result.observation(0);
  need(observed.valid() && observed.rank()==2 && observed.extent(0)==b && observed.extent(1)==k,
       "observation shape");

  F d(b*k), q(r*k), e(b*r);
  float a=0.F;
  for (Shape i=0;i<b;++i)
    for (Shape j=0;j<r;++j)
      for (Shape h=0;h<k;++h) {
        auto at=(i*r+j)*k+h;
        volatile float delta=x[at]-original[at], ratio=original[at]/x[at];
        d[i*k+h]=plus(d[i*k+h],delta);
        q[j*k+h]=plus(q[j*k+h],ratio);
        e[i*r+j]=plus(e[i*r+j],times(x[at],x[at]));
        a=plus(a,plus(x[at],original[at]));
      }
  auto compare=[&](const F &result,const F &expected) {
    need(result.front()==untouched && result.back()==untouched,"axis canary");
    for (Shape i=0;i<expected.size();++i) need(same(result[i+1],expected[i]),"axis fold");
  };
  compare(middle,d); compare(first,q); compare(last,e);
  for (Shape i=0;i<d.size();++i) {
    middle[i+1]=untouched;
    need(same(observed.data()[i],d[i]),"observation ownership");
  }
  need(same(total,a),"full sum");
  x.resize(n); original.resize(n);
  if (!shortDot) need(same(dot,inner(x,original)),"strict product sum");
}

// No large caller allocation: both reads, the publication and the map
// are empty. Only dropping the middle axis exposes 2^62 floats.
static void disappearingZero() {
  constexpr m::Shape h=1ULL<<31;
  Cube x{nullptr,{h,0,h},0};
  Cube early{nullptr,{h,0,h},0,m::Access::read_write};
  auto result=checked([&] {
    return pipeline(x,x,early,{},{},{},{},{},h,0,h,0);
  });
  need(!result && result.error()==m::Error::extent_overflow &&
       result.completed_frontier()==4 && result.failed_frontier()==5 &&
       result.completed_effect_frontier()==3 && result.publication_count()==1 &&
       !result.observation_count() && result.failure_location().file &&
       result.failure_location().line==sumLine, "zero axis hid output overflow");
}

int main() {
  disappearingZero();
  exercise(2,3,5,3,false);
  exercise(3,5,2,5,true);
  exercise(1,1,1,1,false);
  exercise(1,1,1,1,false,true);
  exercise(1,1,2,1,false);
  exercise(1,3,1,3,false);
  exercise(1,1,3,1,false);
  exercise(1,2,2,2,false);
  exercise(3,1,1,1,false);
  exercise(2,3,4,3,false,true);
  exercise(0,3,5,3,false);
  exercise(2,0,5,0,false);
  exercise(2,3,0,3,false);
  exercise(2,3,5,4,false);
  exercise(0,3,5,4,true);
  std::puts("map sums passed");
}
