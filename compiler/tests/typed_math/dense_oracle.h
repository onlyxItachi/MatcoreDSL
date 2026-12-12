// Independent serial FP32 oracle. First, A[0] and Final deliberately overlap.
// The first observation must survive both a late read and a second publication.
static void exercise(unsigned fault,m::Shape d,m::Shape n,m::Shape k,float bias,float scale) {
  const auto count=d*n*k, cells=n*k;
  F x(count), y(count), a(cells+1), b(cells), w(k);
  for (unsigned i=0;i<count;++i) {
    x[i]=float(int(i%7)-3)*0.25F;
    y[i]=float(int(i%5)-2)*0.375F;
  }
  for (unsigned i=0;i<cells;++i) {a[i]=float(i+2); b[i]=float(int(i%4)-2);}
  for (unsigned i=0;i<k;++i) w[i]=float(i+1)*0.5F;
  if (count==6) {
    x={0x1p24F,1,-0x1p24F,3,0.25F,-1};
    y.assign(count,1.0F);
  }
  float contracted=0.0F;
  for (unsigned i=0;i<count;++i)
    contracted=plus(contracted,times(times(plus(x[i],bias),y[i]),scale));
  float want=0.0F;
  for (unsigned i=0;i<n;++i) {
    float row=0.0F;
    for (unsigned j=0;j<k;++j) {
      const auto pos=i*k+j;
      auto elt=plus(pos ? a[pos] : contracted,b[pos]);
      row=plus(row,times(times(elt,contracted),w[j]));
    }
    want=plus(want,row);
  }
  const auto original=a;
  const auto r=fault==1?k:n,c=fault==1?n:k;
  const auto h=fault==2?k:n,l=fault==2?n:k;
  auto result=checked([&]{
    return pipeline({x.data(),{d,n,k},count,m::Access::read_only},
                    {y.data(),{d,r,c},count,m::Access::read_only},bias,scale,one(a.data()),
                    {a.data(),n,k,cells,m::Access::read_only},{b.data(),h,l,cells,m::Access::read_only},
                    vec(w.data(),k,k),one(a.data(),fault==3?0:1),d,n,k,r,c,h,l);
  });
  for(unsigned i=1;i<a.size();++i) need(same(a[i],original[i]),"neighbor overwritten");
  if (fault==1) {
    failed(result,4,m::Error::shape_mismatch,0,0,productLine);
    need(same(a[0],original[0]),"failed before publication"); return;
  }
  if (fault==2) failed(result,11,m::Error::shape_mismatch,8,1,addLine);
  else if (fault==3) failed(result,16,m::Error::insufficient_capacity,8,1,lastLine);
  else done(result,18,2);
  need(same(a[0],fault ? contracted : want),"cross-rank value or alias order");
  a[0]=719;
  observed(result.observation(0),contracted);
  if (!fault) observed(result.observation(1),want);
}
int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE");
  for(unsigned fault=0;fault<=3;++fault) {
    exercise(fault,2,2,3,0.125F,-1.5F);
    exercise(fault,3,0,7,1,2); // equal flat lengths do not prove axis equality
  }
  exercise(0,1,2,3,0,1); // serial cancellation
  exercise(0,0,3,2,1,2); // empty contraction feeding a nonempty matrix
  exercise(0,2,2,0,-0.0F,1);
  exercise(0,2,3,5,std::numeric_limits<float>::infinity(),1);
  // (-0.75 - 1.25) * -0.75 = 1.5; ties-even gives two subnormal units, not zero.
  exercise(0,1,1,1,-1.25F,std::numeric_limits<float>::denorm_min());
  std::puts("dense oracle passed");
}
