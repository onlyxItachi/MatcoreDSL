// This oracle deliberately indexes the smaller inputs, not a dense copy
// or a common broadcast helper. Calls include overlapping publication.
static void exercise(Shape b, Shape n, Shape k, Shape h, Shape w, Shape g, bool shortOut=false) {
  constexpr float pad=-887.F;
  constexpr auto rw=m::Access::read_write;
  const auto volume=b*n*k;
  F x(volume), backing(1+volume+h*w,pad), gains(g);
  F first(2+n*k,pad), second(2+n*k,pad), ratio(2+volume,pad);
  for (Shape i=0;i<volume;++i) x[i]=float(int(i%23)-11)*0.25F;
  for (Shape i=0;i<h*w;++i) backing[i]=float(int(i%17)-8)*0.125F;
  for (Shape i=0;i<g;++i) gains[i]=i==0 ? 3.F : i==1 ? -0.F : 0x1p-74F;
  if (b==3 && n==3 && k==3 && h==3 && w==3) {
    backing[0]=backing[3]=backing[6]=0.F;
    x[0]=4096.F; x[9]=x[18]=1.F;
  }
  const F original=x, v=backing;
  float total=pad;
  auto r=checked([&] {
    return pipeline({x.data(),{b,n,k},volume},{backing.data(),{h,w},h*w},{gains.data(),{g},g},
                    {backing.data()+1,{b,n,k},volume,rw},{first.data()+1,{n,k},n*k,rw},
                    {second.data()+1,{n,k},n*k,rw},{ratio.data()+1,{b,n,k},volume,rw},
                    one(&total,shortOut?0:1),b,n,k,h,w,g);
  });
  const bool bad1=h!=b || w!=n, bad2=h!=n || w!=k;
  if (bad1) failed(r,6,m::Error::shape_mismatch,5,1,rowLine);
  else if (bad2) failed(r,12,m::Error::shape_mismatch,11,2,colLine);
  else if (g!=n) failed(r,18,m::Error::shape_mismatch,17,3,gainLine);
  else if (shortOut) failed(r,26,m::Error::insufficient_capacity,22,4,publishLine);
  else done(r,28,5);
  need(first.front()==pad && first.back()==pad && second.front()==pad && second.back()==pad &&
       ratio.front()==pad && ratio.back()==pad && same(v[0],backing[0]),"canary damage");
  F a(n*k), c(n*k);
  float z=0.F, wrongRow=0.F, wrongBatch=0.F;
  for (Shape i=0;i<volume;++i) {
    const Shape u=i/(n*k), t=i/k%n, d=i%k;
    need(same(x[i],original[i]) && same(backing[i+1],x[i]) &&
         same(r.observation(0).data()[i],x[i]),"aliased prefix");
    if (!bad1) {
      volatile float delta=x[i]-v[u*w+t];
      a[t*k+d]=plus(a[t*k+d],times(delta,delta));
    }
    if (!bad1 && !bad2) {
      volatile float delta=x[i]-v[t*w+d];
      c[t*k+d]=plus(c[t*k+d],times(delta,delta));
    }
    if (!bad1 && !bad2 && g==n) {
      volatile float q=x[i]/gains[t];
      const float expected=times(q,q);
      need(same(ratio[1+i],expected),"projected ratio");
      ratio[1+i]=pad;
      need(same(r.observation(3).data()[i],expected),"owned ratio");
      z=plus(z,times(x[i],gains[d]));
      wrongRow=plus(wrongRow,times(x[i],gains[t]));
      wrongBatch=plus(wrongBatch,times(x[i],gains[u]));
    } else need(ratio[i+1]==pad,"write after failure");
  }
  for (Shape i=0;i<n*k;++i) {
    need(same(first[i+1],bad1 ? pad : a[i]) && same(second[i+1],bad1 || bad2 ? pad : c[i]),
         "projected loss or late write");
    first[i+1]=second[i+1]=pad;
    if (!bad1) need(same(r.observation(1).data()[i],a[i]),"first loss observation");
    if (!bad1 && !bad2) need(same(r.observation(2).data()[i],c[i]),"second loss observation");
  }
  if (b==3 && !bad1 && !bad2)
    need(a[0]==0x1p24F && a[1]!=c[1],"rounding or offset fixture lost discrimination");
  if (volume && r.ok())
    need(z!=wrongRow && z!=wrongBatch,"weighted total must discriminate both wrong axes");
  need(same(total,r.ok() ? z : pad),"full sum or late write");
  if (r.ok()) observed(r.observation(4),z);
}

int main() {
  exercise(3,3,3,3,3,3);
  exercise(5,5,5,5,5,5);
  exercise(3,3,3,3,3,3,true);
  exercise(3,3,3,3,3,1);
  exercise(2,3,4,2,3,3);
  exercise(2,3,4,3,2,3);
  exercise(0,3,4,0,3,3);
  exercise(0,3,4,0,4,3);
  exercise(0,0,0,0,0,0);
  std::puts("projected chains passed");
}
