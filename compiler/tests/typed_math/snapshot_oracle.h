// A storage snapshot is representation-preserving, even for an sNaN;
// subsequent add has the independent strict arithmetic contract.
static void exercise(unsigned bits,unsigned fault,bool alias) {
  float cell=std::bit_cast<float>(bits), copy=321, separate=8, guard=7;
  const float bias=-0.5F;
  auto readOnly=[](float *p, bool bad) {
    return S{p,bad ? 0ULL : 1ULL,m::Access::read_only};
  };
  auto result=checked([&] {
    return pipeline(readOnly(&cell,fault==1),one(&copy),bias,one(&cell),
                    readOnly(alias?&cell:&separate,fault==2),readOnly(&guard,fault==3),
                    one(&cell,fault==4?0:1));
  });
  if (fault==1) {
    failed(result,1,m::Error::insufficient_capacity,0,0,earlyLine);
    need(std::bit_cast<unsigned>(cell)==bits && copy==321,"invalid first read changed external state");
    return;
  }
  need(std::bit_cast<unsigned>(copy)==bits,"scalar storage representation changed");
  if (fault==2) failed(result,6,m::Error::insufficient_capacity,5,2,lateLine);
  else if (fault==3) failed(result,7,m::Error::insufficient_capacity,5,2,deadLine);
  else if (fault==4) failed(result,9,m::Error::insufficient_capacity,5,2,lastLine);
  else done(result,11,3);
  float expected=fault ? bias : plus(std::bit_cast<float>(bits),alias?bias:separate);
  need(same(cell,expected) && guard==7 && separate==8,"wrong read/alias order or failure prefix");
  cell=copy=0.0F;
  const auto &first=result.observation(0);
  need(first.valid() && first.rank()==0 && first.data() &&
       std::bit_cast<unsigned>(first.data()[0])==bits,"first observation did not own the original bits");
  observed(result.observation(1),bias);
  if (!fault) observed(result.observation(2),expected);
}
int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE");
  for (auto bits : {0x40c00000U,0x80000000U,0x00000001U,0x7fc12345U,0x7f812345U,0xff800000U}) {
    exercise(bits,0,true); exercise(bits,0,false);
  }
  for (unsigned fault=1;fault<=4;++fault) exercise(0x40c00000U,fault,true);
  std::puts("scalar snapshots passed");
}
