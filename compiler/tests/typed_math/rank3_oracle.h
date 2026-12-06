#include <array>
using D3=std::array<m::Shape,3>;
static T3 view3(float *data,D3 d,m::Shape capacity) {
  return {data,{d[0],d[1],d[2]},capacity,m::Access::read_write};
}
static void observed3(const m::Observation &o,D3 d,const F &want) {
  need(o.valid() && o.rank()==3 && o.rows()==0 && o.columns()==0 && o.extent(3)==0,"nonmatrix rank-three observation");
  for (unsigned axis=0;axis<3;++axis) need(o.extent(axis)==d[axis],"owning observation lost logical axis");
  for (std::size_t i=0;i<want.size();++i) need(same(o.data()[i],want[i]),"owning tensor observation lost data");
}
static void check3(D3 shape,F x,F y,unsigned fault=0,bool overlap=false) {
  // Count is supplied independently of the shape product (legitimately huge empty shapes).
  const auto n=x.size(); need(y.size()==n,"fixture input size");
  F shared=x; shared.push_back(11.5F); F z,late;
  for (std::size_t i=0;i<n;++i) z.push_back(plus(x[i],y[i]));
  late=z;
  if (overlap && n) { for(std::size_t i=0;i+1<n;++i) late[i]=z[i+1]; late.back()=shared.back(); }
  float sum=0.0F;
  // Source order, last axis contiguous. Only traverse nonempty domains.
  if (n) for(m::Shape i=0;i<shape[0];++i) for(m::Shape j=0;j<shape[1];++j)
    for(m::Shape k=0;k<shape[2];++k) sum=plus(sum,late[(i*shape[1]+j)*shape[2]+k]);
  D3 perm={shape[1],shape[2],shape[0]},rhs=fault==1?perm:shape,dst=fault==2?perm:shape;
  float out=235; float *data=n?shared.data():nullptr;
  auto r=checked([&]{return pipeline(view3(data,shape,n),view3(n?y.data():nullptr,rhs,n),
      view3(data,dst,n),view3(data && overlap?data+1:data,shape,fault==3?0:n),
      one(&out,fault==4?0:1),-0.0F,shape[0],shape[1],shape[2],rhs[0],rhs[1],rhs[2]);});
  if (fault==1 || fault==2) {
    failed(r,fault==1?3:4,m::Error::shape_mismatch,0,0,fault==1?mapLine:pubLine);
    for (std::size_t i=0;i<n;++i) need(same(shared[i],x[i]),"early failure changed a tensor");
  } else {
    for (std::size_t i=0;i<n;++i) need(same(shared[i],z[i]),"tensor publication differs");
    if (fault) failed(r,fault==3?6:9,m::Error::insufficient_capacity,5,1,fault==3?lateLine:scoreLine);
    else {
      done(r,11,2); const auto expected=plus(sum,-0.0F);
      need(same(out,expected),"wrong lexicographic f32 result"); out=235; observed(r.observation(1),expected);
    }
    if (n) shared[0]=33;
    observed3(r.observation(0),shape,z);
  }
  need(out==235 && shared.back()==11.5F,"failure/guard overwrite");
}
int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"oracle RNE");
  F a,b; for(int i=0;i<24;++i){a.push_back(float(i-11)); b.push_back(float((i%4)-2));}
  for(unsigned f=0;f<=4;++f) check3({2,3,4},a,b,f,true);
  // Every wrong axis nesting gives a distinct answer, none equal to -0.75.
  F order={0x1p24F,-2,1,-0x1p24F,4,-0.25F,0.5F,-4};
  float serial=0.0F;for(float v:order)serial=plus(serial,v);need(same(serial,-0.75F),"bad order fixture");
  check3({2,2,2},order,F(8,-0.0F));
  const auto den=std::numeric_limits<float>::denorm_min(),inf=std::numeric_limits<float>::infinity();
  check3({1,1,2},{den,den},{-0.0F,-0.0F});
  check3({1,1,2},{-0.0F,-0.0F},{-0.0F,-0.0F});
  check3({1,2,2},{inf,-inf,std::numeric_limits<float>::quiet_NaN(),den},F(4,-0.0F));
  for(D3 d : {D3{2,0,3},D3{2,3,0},D3{0,0x7fffffffffffffffULL,0x7fffffffffffffffULL}})
    for(unsigned f=0;f<=2;++f) check3(d,{},{},f);
  std::puts("rank-three oracle passed");
}
