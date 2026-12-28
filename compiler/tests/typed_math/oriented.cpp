// Work aliases A throughout. The second pair and final fold need the
// initial snapshot, but the intervening read must see the second answer.
static void exercise(Shape k, Shape width, Shape length) {
  F a={0.F,5.F,-4.F,7.F, 3.F,-1.F,0.5F,-8.F, 13.F,-2.F,1.F,-0.F};
  F b={3.F,-5.F,2.F,-7.F}, t(36);
  for (unsigned i=0;i<t.size();++i) t[i]=float(i+1)*0.125F;
  t[0]=0x1p24F;
  t[12]=t[24]=1.F;
  t[1]=-0.F;
  const F original=a;
  auto r=checked([&] {
    return pipeline({a.data(),{3,4},12},{b.data(),{length},4},{t.data(),{k,3,width},36},
                    {a.data(),{3,4},12,m::Access::read_write},k,width,length);
  });
  if (length!=4) failed(r,4,m::Error::shape_mismatch,0,0,leftLine);
  else if (width!=4) failed(r,23,m::Error::shape_mismatch,22,3,planeLine);
  else done(r,29,4);

  for (unsigned i=0;i<12;++i) {
    const float v=b[i%4], y=original[i];
    volatile float left=v-y, right=y-v;
    const float first=plus(left,left), second=plus(right,right);
    volatile float diff=v-second, gap=v-plus(diff,diff), third=gap/v;
    float sum=0.F;
    if (r.ok()) for (Shape j=0;j<k;++j) {
      const float x=t[12*j+i];
      volatile float quotient=y/x, residual=x-quotient;
      sum=plus(sum,residual);
    }
    if (r.ok() && k==3 && !i) need(sum==0x1p24F,"ordered fold discriminator");
    need(same(a[i],length!=4 ? y : width!=4 ? third : sum),"wrong publication prefix");
    a[i]=-987.F;
    const float expected[]={first,second,third,sum};
    for (unsigned j=0;j<r.observation_count();++j) {
      auto o=r.observation(j);
      need(o.valid() && o.rank()==2 && o.extent(0)==3 && o.extent(1)==4 &&
           same(o.data()[i],expected[j]),"wrong oriented snapshot");
    }
  }
}

int main() {
  exercise(3,4,4);
  exercise(0,4,4);
  exercise(3,4,3);
  exercise(3,3,4);
  exercise(0,3,4);
  std::puts("oriented projections passed");
}
