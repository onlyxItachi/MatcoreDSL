static m::Storage mat(float *data,m::Shape rows,m::Shape cols,m::Shape capacity) {
  return {data,rows,cols,capacity,m::Access::read_write};
}
template<class C> static void matrixChain(C call,unsigned gemmLine,unsigned publishLine) {
  auto test=[&](F a,F b,m::Shape mrows,m::Shape k,m::Shape kb,m::Shape cols,float bias,unsigned fault=0) {
    float out=719;
    float want=0.0F;
    if (mrows && cols && k==kb)
      for(m::Shape i=0;i<mrows;++i) for(m::Shape j=0;j<cols;++j) {
        float p=0.0F;
        for(m::Shape d=0;d<k;++d) p=plus(p,times(a[i*k+d],b[d*cols+j]));
        const float q=plus(p,bias);
        want=plus(want,times(q,q));
      }
    auto r=checked([&]{return call(mat(a.data(),mrows,k,a.size()),mat(b.data(),kb,cols,b.size()),
                                  bias,one(&out,fault==2?0:1),mrows,k,kb,cols);});
    if(fault==1) failed(r,3,m::Error::shape_mismatch,0,0,gemmLine);
    else if(fault==2) failed(r,7,m::Error::insufficient_capacity,0,0,publishLine);
    else {
      done(r,9,1);need(same(out,want),"wrong full-matrix polynomial");
      out=719; observed(r.observation(0),want);
    }
    need(out==719,"uncommitted scalar destination changed");
  };
  test({1,-2,3,4,-5,6},{-1,2,3,-4,2,-1},2,3,3,2,1.25F);
  test({1,2,3,-4},{-1,2,3,0.5F,4,-2},2,2,2,3,-0.75F);
  test({},{},2,0,0,3,1.5F);       // nonempty zero-K GEMM, then six biased squares
  test({},{},0,0,0,0x7fffffffffffffffULL,1.5F); // valid huge empty logical result
  test({-1,1.0F+0x1p-23F},{1,1.0F-0x1p-23F},1,2,2,1,0.0F); // FMA would survive the square
  test({std::numeric_limits<float>::infinity()},{0},1,1,1,1,2.0F);
  test({1,2},{1},1,2,1,1,2,1);
  test({1},{1},1,1,1,1,2,2);
}
template<class C> static void matrixFold(C call,unsigned pubLine,unsigned lateLine,unsigned mulLine,unsigned outLine) {
  auto test=[&](F original,F right,m::Shape rows,m::Shape cols,float bias,bool alias,unsigned fault=0) {
    F shared=original; shared.push_back(13.5F); F shifted;
    for(float x:original) shifted.push_back(plus(x,bias));
    const auto n=original.size();
    // Dst aliases X. An offset late view must see the publication, while
    // x in the subsequent Mul must still mean the original immutable read.
    float want=0.0F;
    for(std::size_t i=0;i<n;++i) {
      const float y=alias?(i+1<n?shifted[i+1]:shared.back()):right[i];
      want=plus(want,times(original[i],y));
    }
    bool perm=fault==3;
    auto p=perm?cols:rows,q=perm?rows:cols;
    float out=719;
    auto r=checked([&]{return call(mat(shared.data(),rows,cols,n),bias,
        mat(shared.data(),fault==1?cols:rows,fault==1?rows:cols,n),
        mat(alias?shared.data()+1:right.data(),p,q,fault==2?0:n),
        one(&out,fault==4?0:1),rows,cols,p,q);});
    if (fault==1) {
      failed(r,3,m::Error::shape_mismatch,0,0,pubLine);
      for(std::size_t i=0;i<n;++i) need(same(shared[i],original[i]),"early failure changed matrix");
    } else {
      if(fault==2) failed(r,5,m::Error::insufficient_capacity,4,1,lateLine);
      else if(fault==3) failed(r,6,m::Error::shape_mismatch,4,1,mulLine);
      else if(fault==4) failed(r,8,m::Error::insufficient_capacity,4,1,outLine);
      else {done(r,10,2);need(same(out,want),"wrong matrix fold");out=719;observed(r.observation(1),want);}
      for(std::size_t i=0;i<n;++i) need(same(shared[i],shifted[i]),"matrix publication lost");
      auto o=r.observation(0);
      need(o.valid() && o.rank()==2 && o.rows()==rows && o.columns()==cols &&
           o.extent(0)==rows && o.extent(1)==cols,"matrix observation lost shape");
      if(n) shared[0]=42;
      for(std::size_t i=0;i<n;++i) need(same(o.data()[i],shifted[i]),"matrix observation is not owned");
    }
    need(out==719 && shared.back()==13.5F,"out-of-view or failed write");
  };
  for(unsigned f=0;f<=4;++f) test({1,-2,4,5,-3,6},{},2,3,1.5F,true,f);
  // Strict serial result 2; column-major traversal 2.25; row partial sums 1.
  F order={-0x1p24F,.25F,1,0x1p24F,-1,2}; float serial=0.0F;
  for(float y:order) serial=plus(serial,y);
  need(serial==2,"bad signed reduction control");
  test(F(6,1.0F),order,2,3,0,false);
  test({1},{std::numeric_limits<float>::denorm_min()},1,1,0,false);
  test({-0.0F,-0.0F},{1,1},1,2,-0.0F,false);
  test({},{},0,7,0,false); test({},{},0,7,0,false,3); // both counts zero, axes unequal
}
