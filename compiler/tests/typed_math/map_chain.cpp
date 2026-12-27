// Appended after strict_oracle.h for the executable and the ordinary SDK caller.
static float twiceSquare(float x) {
  const float square = times(x,x);
  return plus(square,square);
}

static void exercise(Shape n, Shape rows, Shape k, bool shortTotal = false) {
  constexpr float untouched = -777.F;
  constexpr float left[] = {1.F, -3.F, 0x1p-74F, 0.F, -0.F, 5.F, INFINITY, NAN};
  constexpr float right[] = {-0x1p-24F, 7.F, 0.F, -0.F, 3.F, 9.F, INFINITY, 1.F};
  const Shape count = 2*n, other = rows*k;
  F x(count), y((count > other ? count : other)+2, untouched), ratio(count+2, untouched);
  for (Shape i=0; i<count; ++i) x[i] = left[i%8];
  for (Shape i=0; i<other; ++i) y[i] = right[i%8];
  if (n==3 && rows==2 && k==3) {
    // x+y starts at 4096, x-y at 8. Each next term is exactly half
    // an ulp of the first in BOTH folds; collecting them first fails.
    x[0] = 2052.F;
    y[0] = 2044.F;
    for (Shape i=1; i<count; ++i) { x[i] = 1.F; y[i] = 0.F; }
  }
  const F originalX = x, original = y;
  F axis(4, untouched);
  float total = untouched;
  const auto rw = m::Access::read_write;
  auto result = checked([&] {
    // Two overlapping writes must leave both read snapshots alive.
    return pipeline({x.data(), {1,2,1,1,1,1,1,n}, count},
                    {y.data(), {1,rows,1,1,1,1,1,k}, other},
                    {y.data()+1, {1,2,1,1,1,1,1,n}, count, rw},
                    {ratio.data()+1, {1,2,1,1,1,1,1,n}, count, rw},
                    {axis.data()+1, {1,2,1,1,1,1,1}, 2, rw},
                    one(&total,shortTotal ? 0 : 1), n, rows, k);
  });
  const bool mismatch = rows!=2 || k!=n;
  if (mismatch)
    failed(result,5,m::Error::shape_mismatch,4,1,mapLine);
  else if (shortTotal)
    failed(result,29,m::Error::insufficient_capacity,20,4,totalLine);
  else
    done(result,31,5);
  need(same(y.front(),original.front()) && same(y[count+1],original[count+1]) &&
       ratio.front()==untouched && ratio.back()==untouched &&
       axis.front()==untouched && axis.back()==untouched, "publication canary");
  for (Shape j=0; j<(mismatch ? 1U : 4U); ++j) {
    const auto o = result.observation(j);
    need(o.valid() && o.rank()==(j==3 ? 7 : 8), "observation rank");
    for (unsigned a=0; a<o.rank(); ++a)
      need(o.extent(a)==(a==1 ? 2 : a==7 ? n : 1), "observation shape");
  }
  float sum = 0.F, sums[2] = {};
  for (Shape i=0; i<count; ++i) {
    const float a = originalX[i], b = original[i];
    need(same(x[i],a) && same(result.observation(0).data()[i],a), "input or first observation changed");
    if (mismatch) {
      need(same(y[i+1],a) && ratio[i+1]==untouched, "publication after failed guard");
      continue;
    }
    volatile float delta = a-b, quotient = b/a;
    const float twice = twiceSquare(delta), scaled = twiceSquare(quotient);
    if (!i && n!=3) need(twice==2.F, "round before squaring midpoint");
    need(same(y[i+1],twice) && same(ratio[i+1],scaled), "prefix collision or rounding");
    y[i+1] = ratio[i+1] = untouched;
    need(same(result.observation(1).data()[i],twice) &&
         same(result.observation(2).data()[i],scaled), "map observation ownership");
    sums[i/n] = plus(sums[i/n],twiceSquare(plus(a,b)));
    sum = plus(sum,twiceSquare(twiceSquare(twice)));
  }
  if (mismatch) {
    need(axis[1]==untouched && axis[2]==untouched && total==untouched, "late reduction");
    return;
  }
  if (n==3) need(sums[0]==0x1p25F && sums[1]==6.F && sum==0x1p31F, "fold order control");
  for (unsigned j=0; j<2; ++j) {
    need(same(axis[j+1],sums[j]), "axis reduction");
    axis[j+1] = untouched;
    need(same(result.observation(3).data()[j],sums[j]), "axis observation ownership");
  }
  need(same(total,shortTotal ? untouched : sum), "full reduction or partial publication");
  total = untouched;
  if (!shortTotal) observed(result.observation(4),sum);
}

int main() {
  need(std::fesetenv(FE_DFL_ENV)==0, "oracle RNE");
  exercise(3,2,3);
  exercise(17,2,17);
  exercise(1,2,1,true);
  exercise(0,2,0);
  exercise(6,3,4,true); // same volume; first map must fail before short Total
  exercise(0,3,0);      // empty inputs do not waive shape checks
  exercise(4,2,3);
  T x{nullptr,{1,2,1,1,1,1,1,0},0};
  T y{nullptr,{1,1ULL<<63,1,1,1,1,1,0},0};
  auto result = checked([&] { return pipeline(x,y,{},{},{},{},0,1ULL<<63,0); });
  failed(result,2,m::Error::extent_overflow,0,0,readYLine);
  std::puts("map chains passed");
}
