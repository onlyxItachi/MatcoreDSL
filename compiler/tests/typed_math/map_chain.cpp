// Appended after strict_oracle.h for the executable and the ordinary SDK caller.
static float twiceSquare(float x) {
  const float square = times(x,x);
  return plus(square,square);
}

static void exercise(Shape n, Shape rows, Shape k, bool shortTotal = false,
                     Shape depth = 1, bool shortMiddle = false) {
  constexpr float untouched = -777.F;
  constexpr float left[] = {1.F, -3.F, 0x1p-74F, 0.F, -0.F, 5.F, INFINITY, NAN};
  constexpr float right[] = {-0x1p-24F, 7.F, 0.F, -0.F, 3.F, 9.F, INFINITY, 1.F};
  const Shape count = 2*depth*n, other = rows*depth*k;
  F x(count), y((count > other ? count : other)+2, untouched), ratio(count+2, untouched);
  for (Shape i=0; i<count; ++i) x[i] = left[i%8];
  for (Shape i=0; i<other; ++i) y[i] = right[i%8];
  const bool foldControl = n==3 && rows==2 && k==3 && depth==1;
  if (foldControl) {
    // x+y starts at 4096, x-y at 8. Each next term is exactly half
    // an ulp of the first in BOTH folds; collecting them first fails.
    x[0] = 2052.F;
    y[0] = 2044.F;
    for (Shape i=1; i<count; ++i) { x[i] = 1.F; y[i] = 0.F; }
  }
  const bool strided = n==5 && rows==2 && k==5 && depth==3;
  if (strided) {
    for (Shape i=0; i<count; ++i) {
      y[i] = float(3+i%7);
      x[i] = y[i]*float(i+1)+1.F;
    }
    // Two interleaved lanes: [4096,1,1] and [1/3,0,0] before squaring.
    for (Shape d=0; d<depth; ++d) {
      x[d*n] = (d ? 1.F : 4096.F)*y[d*n];
      x[d*n+1] = d ? 0.F : 1.F;
      y[d*n+1] = 3.F;
    }
  }
  const F originalX = x, original = y;
  F axis(2*depth+2, untouched), middle(2*n+2, untouched);
  float total = untouched;
  const auto rw = m::Access::read_write;
  auto result = checked([&] {
    // Two overlapping writes must leave both read snapshots alive.
    return pipeline({x.data(), {1,2,1,1,depth,1,1,n}, count},
                    {y.data(), {1,rows,1,1,depth,1,1,k}, other},
                    {y.data()+1, {1,2,1,1,depth,1,1,n}, count, rw},
                    {ratio.data()+1, {1,2,1,1,depth,1,1,n}, count, rw},
                    {axis.data()+1, {1,2,1,1,depth,1,1}, 2*depth, rw},
                    one(&total,shortTotal ? 0 : 1),
                    {middle.data()+1, {1,2,1,1,1,1,n}, shortMiddle ? 2*n-1 : 2*n, rw},
                    n, rows, k, depth);
  });
  const bool mismatch = rows!=2 || k!=n;
  if (mismatch)
    failed(result,5,m::Error::shape_mismatch,4,1,mapLine);
  else if (shortTotal)
    failed(result,29,m::Error::insufficient_capacity,20,4,totalLine);
  else if (shortMiddle)
    failed(result,35,m::Error::insufficient_capacity,30,5,publishLine);
  else
    done(result,37,6);
  need(same(y.front(),original.front()) && same(y[count+1],original[count+1]) &&
       ratio.front()==untouched && ratio.back()==untouched &&
       axis.front()==untouched && axis.back()==untouched &&
       middle.front()==untouched && middle.back()==untouched, "publication canary");
  if (mismatch || shortTotal || shortMiddle)
    for (float v : middle) need(v==untouched, "partial or late middle publication");
  for (Shape j=0; j<(mismatch ? 1U : 4U); ++j) {
    const auto o = result.observation(j);
    need(o.valid() && o.rank()==(j==3 ? 7 : 8), "observation rank");
    for (unsigned a=0; a<o.rank(); ++a)
      need(o.extent(a)==(a==1 ? 2 : a==4 ? depth : a==7 ? n : 1), "observation shape");
  }
  float sum = 0.F;
  F sums(2*depth);
  for (Shape i=0; i<count; ++i) {
    const float a = originalX[i], b = original[i];
    need(same(x[i],a) && same(result.observation(0).data()[i],a), "input or first observation changed");
    if (mismatch) {
      need(same(y[i+1],a) && ratio[i+1]==untouched, "publication after failed guard");
      continue;
    }
    volatile float delta = a-b, quotient = b/a;
    const float twice = twiceSquare(delta), scaled = twiceSquare(quotient);
    if (!i && !foldControl && !strided) need(twice==2.F, "round before squaring midpoint");
    need(same(y[i+1],twice) && same(ratio[i+1],scaled), "prefix collision or rounding");
    y[i+1] = ratio[i+1] = untouched;
    need(same(result.observation(1).data()[i],twice) &&
         same(result.observation(2).data()[i],scaled), "map observation ownership");
    sums[i/n] = plus(sums[i/n],twiceSquare(plus(a,b)));
    sum = plus(sum,twiceSquare(twiceSquare(twice)));
  }
  if (mismatch) {
    for (float v : axis) need(v==untouched, "late axis reduction");
    need(total==untouched, "late reduction");
    return;
  }
  if (foldControl) need(sums[0]==0x1p25F && sums[1]==6.F && sum==0x1p31F, "fold order control");
  for (Shape j=0; j<2*depth; ++j) {
    need(same(axis[j+1],sums[j]), "axis reduction");
    axis[j+1] = untouched;
    need(same(result.observation(3).data()[j],sums[j]), "axis observation ownership");
  }
  need(same(total,shortTotal ? untouched : sum), "full reduction or partial publication");
  total = untouched;
  if (shortTotal) return;
  observed(result.observation(4),sum);
  if (shortMiddle) return;
  const auto o = result.observation(5);
  need(o.valid() && o.rank()==7, "middle rank");
  for (unsigned a=0; a<7; ++a)
    need(o.extent(a)==(a==1 ? 2 : a==6 ? n : 1), "middle shape");
  for (Shape batch=0; batch<2; ++batch)
    for (Shape col=0; col<n; ++col) {
      float expected = 0.F;
      for (Shape d=0; d<depth; ++d) {
        const Shape i = (batch*depth+d)*n+col;
        volatile float p = originalX[i]/original[i];
        expected = plus(expected,twiceSquare(p));
      }
      const Shape j = batch*n+col;
      // Gathering the two small terms first gives 2^25 + 4. Rounding
      // exact 2/9 only at the end gives the preceding float.
      if (strided && j==0) need(expected==0x1p25F, "middle fold control");
      if (strided && j==1) need(expected==0x1.c71c74p-3F, "middle division control");
      need(same(middle[j+1],expected), "middle fold");
      middle[j+1] = untouched;
      need(same(o.data()[j],expected), "middle observation ownership");
    }
}

// All earlier non-scalar outputs are empty. Dropping axis 4 exposes 2^62
// elements, so its extent failure must precede the invalid destination.
static void disappearingZero() {
  constexpr Shape n = 1ULL<<61;
  const auto rw = m::Access::read_write;
  T x{nullptr,{1,2,1,1,0,1,1,n},0,rw};
  R rows{nullptr,{1,2,1,1,0,1,1},0,rw};
  float total = -1.F;
  auto result = checked([&] { return pipeline(x,x,x,x,rows,one(&total),{},n,2,n,0); });
  failed(result,34,m::Error::extent_overflow,30,5,middleLine);
  need(same(total,0.F), "lost earlier sum");
  observed(result.observation(4),0.F);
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
  exercise(5,2,5,false,3);
  exercise(5,2,5,false,3,true);
  exercise(5,2,5,false,0); // nonempty +0 result, empty reduction extent
  disappearingZero();
  T x{nullptr,{1,2,1,1,1,1,1,0},0};
  T y{nullptr,{1,1ULL<<63,1,1,1,1,1,0},0};
  auto result = checked([&] { return pipeline(x,y,{},{},{},{},{},0,1ULL<<63,0,1); });
  failed(result,2,m::Error::extent_overflow,0,0,readYLine);
  std::puts("map chains passed");
}
