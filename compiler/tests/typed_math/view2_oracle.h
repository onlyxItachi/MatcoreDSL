static void matrixObservation(const m::Observation &o,m::Shape n,m::Shape k,const F &expected) {
  need(o.valid() && o.rank()==2 && o.rows()==n && o.columns()==k &&
       o.extent(0)==n && o.extent(1)==k && o.extent(2)==0,"wrong owned matrix shape");
  for (unsigned i=0;i<expected.size();++i)
    need(o.data() && same(o.data()[i],expected[i]),"wrong owned matrix value");
}

enum class Fault { none, lateShape, lateShort, lateAccess, lateNull, outShort, outAccess, outShape };
static void exercise(Fault fault,bool alias,bool empty) {
  constexpr auto ro=m::Access::read_only,rw=m::Access::read_write;
  const m::Shape n=empty?0:2,k=empty?0x7fffffffffffffffULL:3,count=n*k;
  F x{1,-2,3,-0.0F,std::numeric_limits<float>::denorm_min(),4}, other{-3,0.5F,1,1,1,-2};
  const auto untouched=other;
  x.resize(count);
  // First overwrites X. Late starts one element after X, Out one before.
  // The old x must still feed Mul and the alias must see the new publication.
  F cells(count+4,13), shifted, product;
  for (unsigned i=0;i<count;++i) {
    cells[i+2]=x[i];
    shifted.push_back(plus(x[i],x[i]));
  }
  F expected=cells;
  for (unsigned i=0;i<count;++i) expected[i+2]=shifted[i];
  for (unsigned i=0;i<count;++i)
    product.push_back(times(x[i],alias?expected[i+3]:other[i]));
  if (fault==Fault::none)
    for (unsigned i=0;i<count;++i) expected[i+1]=product[i];
  auto *base=cells.data()+2;
  T late{alias?base+1:other.data(),{n,k},count,ro}, out{base-1,{n,k},count,rw};
  m::Error error=m::Error::ok;
  switch (fault) {
  case Fault::none: break;
  case Fault::lateShape: // shape before capacity, even for two zero products
    late.extents[0]=k; late.extents[1]=n; late.capacity_elements=0; error=m::Error::shape_mismatch; break;
  case Fault::lateShort:
    late.capacity_elements=0; late.data=nullptr; error=m::Error::insufficient_capacity; break;
  case Fault::lateAccess:
    late.access=static_cast<m::Access>(77); late.capacity_elements=0; error=m::Error::invalid_view; break;
  case Fault::lateNull:
    late.data=nullptr; error=m::Error::invalid_view; break;
  case Fault::outShort:
    out.capacity_elements=0; out.access=ro; error=m::Error::insufficient_capacity; break;
  case Fault::outAccess:
    out.access=ro; error=m::Error::access_denied; break;
  case Fault::outShape:
    out.extents[0]=k; out.extents[1]=n; error=m::Error::shape_mismatch; break;
  }
  const auto r=checked([&] {return pipeline({base,n,k,count,ro},n,late,{base,n,k,count,rw},k,out);});
  if (fault==Fault::none) {
    done(r,9,2);
    need(r.completed_effect_frontier()==8,"missing final matrix observation");
  } else if (fault==Fault::outShort || fault==Fault::outAccess || fault==Fault::outShape)
    failed(r,7,error,4,1,outLine);
  else failed(r,5,error,4,1,lateLine);
  need(other==untouched,"read-only disjoint input changed");
  for (unsigned i=0;i<cells.size();++i) {
    need(same(cells[i],expected[i]),"wrong alias order, prefix or out-of-view write");
    cells[i]=719;
  }
  matrixObservation(r.observation(0),n,k,shifted);
  if (fault==Fault::none) matrixObservation(r.observation(1),n,k,product);
}

int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE");
  exercise(Fault::none,false,false);
  for (auto fault : {Fault::none,Fault::lateShape,Fault::lateAccess,Fault::outShape,Fault::outAccess})
    for (bool empty : {false,true}) exercise(fault,true,empty);
  for (auto fault : {Fault::lateShort,Fault::lateNull,Fault::outShort}) exercise(fault,true,false);
  std::puts("view2 oracle passed");
}
