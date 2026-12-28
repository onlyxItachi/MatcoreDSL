// Compiled with the producer's declaration, physical source lines and
// strict_oracle.h, either as a standalone host or an ordinary SDK caller.
static void exercise(Shape n, Shape rows, Shape k, bool shortLate = false) {
  constexpr float untouched = -777.F;
  constexpr float left[] = {1.F, -0.F, 0.F, 0x1p-149F, -0x1p-149F, INFINITY,
                            -INFINITY, 3.F, 7.F, 0x1p100F, -5.F, NAN};
  constexpr float right[] = {-0x1p-24F, -0.F, -0.F, 2.F, 0.F, 1.F,
                             INFINITY, -0.F, 3.F, 1.F, 7.F, 2.F};
  const Shape count = 2*n, other = rows*k;
  const bool mismatch = rows != 2 || k != n;
  F x(count), y((count > other ? count : other)+2, untouched);
  for (Shape i = 0; i < count; ++i) x[i] = left[i%12];
  for (Shape i = 0; i < other; ++i) y[i] = right[i%12];
  const F original = y;
  F ratio(count+2, untouched), cancel = ratio, unit = ratio, late = ratio;
  const auto out = [=](F &v, bool shorten = false) -> T {
    return {v.data()+1, {1,2,1,1,1,1,1,n}, shorten ? 0 : count, m::Access::read_write};
  };
  // First overwrite Y at a one-element offset. Its snapshot is still
  // needed by the very last pair, even on the early-retirement path.
  auto result = checked([&] {
    return pipeline({x.data(), {1,2,1,1,1,1,1,n}, count},
                    {y.data(), {1,rows,1,1,1,1,1,k}, other},
                    out(y), out(ratio), out(cancel), out(unit), out(late, shortLate),
                    n, rows, k);
  });
  if (mismatch) {
    failed(result, 5, m::Error::shape_mismatch, 4, 1, mapLine);
  } else if (shortLate) {
    need(!result && result.failed_frontier()==21 && result.completed_frontier()==20 &&
         result.completed_effect_frontier()==18 && result.error()==m::Error::insufficient_capacity &&
         result.failure_location().file && result.failure_location().line==lateLine &&
         result.publication_count()==5 && result.observation_count()==2, "late publication failure");
  } else {
    need(result.ok() && !result.failed_frontier() && result.completed_frontier()==23 &&
         result.publication_count()==6 && result.observation_count()==3, "pair completion");
  }
  for (Shape j = 0; j < result.observation_count(); ++j) {
    auto observation = result.observation(j);
    need(observation.valid() && observation.rank()==8, "observation rank");
    for (Shape axis = 0; axis < 8; ++axis)
      need(observation.extent(axis)==(axis==7 ? n : axis==1 ? 2 : 1), "observation extent");
  }
  for (const F *v : {&ratio, &cancel, &unit, &late})
    need(v->front()==untouched && v->back()==untouched, "output canary");
  need(same(y.front(),original.front()) && same(y[count+1],original[count+1]), "alias canary");
  for (Shape i = 0; i < count; ++i) {
    const float a = left[i%12], b = original[i];
    need(same(x[i],a) && same(result.observation(0).data()[i],a), "original snapshot");
    if (mismatch) {
      need(same(y[i+1],a) && ratio[i+1]==untouched && cancel[i+1]==untouched &&
           unit[i+1]==untouched && late[i+1]==untouched, "effect after failed map");
      continue;
    }
    // At i=0 the exact difference is halfway between f32 values. Rounding
    // it only after squaring gives 1+2^-23 instead of the required 1.
    volatile float delta = a-b, quotient = b/a, reverse = b-a;
    const float square = times(delta,delta), twice = plus(square,square);
    const float scaled = plus(quotient,quotient), sum = plus(square,scaled);
    const float product = times(a,a), signedDiff = plus(reverse,reverse);
    if (!i) need(twice==2.F, "f32 midpoint control");
    // This element gives inf - inf, not +0 as it would with X in place of square.
    if (i==9) need(std::isinf(sum) && std::isfinite(plus(a,scaled)), "late square control");
    need(same(y[i+1],twice) && same(result.observation(1).data()[i],twice), "rounded square");
    need(same(ratio[i+1],scaled), "division direction or signed zero");
    need(same(cancel[i+1],std::isfinite(sum) ? 0.F : NAN), "invalid self subtraction");
    need(same(unit[i+1],std::isfinite(product) && product!=0.F ? 1.F : NAN), "invalid self division");
    need(same(late[i+1],shortLate ? untouched : signedDiff), "subtraction direction or partial write");
    if (!shortLate) {
      late[i+1] = untouched;
      need(same(result.observation(2).data()[i],signedDiff), "late observation ownership");
    }
  }
}

int main() {
  need(std::fesetenv(FE_DFL_ENV)==0, "oracle RNE");
  // Neither case allocates any elements. A bad axis is a read error;
  // a representable but unequal one is a later map error after effects.
  for (bool tooLarge : {false,true}) {
    const Shape rows=(1ULL<<63)-(tooLarge ? 0 : 1);
    T x{nullptr,{1,2,1,1,1,1,1,0},0};
    T y{nullptr,{1,rows,1,1,1,1,1,0},0};
    T early=x;
    early.access=m::Access::read_write;
    auto result=checked([&] { return pipeline(x,y,early,{},{},{},{},0,rows,0); });
    if (tooLarge) failed(result, 2, m::Error::extent_overflow, 0, 0, readYLine);
    else failed(result, 5, m::Error::shape_mismatch, 4, 1, mapLine);
  }
  exercise(17,2,17);
  exercise(6,2,6,true);
  exercise(0,2,0);
  exercise(6,3,4,true); // same volume; map fails before the short destination
  exercise(0,3,0);      // empty tensors still disagree on an earlier axis
  exercise(4,2,3);      // last axis alone differs
  std::puts("map pairs passed");
}
