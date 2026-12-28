// Appended after strict_oracle.h, or compiled once against the installed SDK.
static float minus(float a, float b) { volatile float r = a - b; return r; }
static float divide(float a, float b) { volatile float r = a / b; return r; }

enum class Samples { finite, contraction, exceptional };

static void exercise(Shape rows, Shape cols, Shape n, Shape k,
                     Samples samples = Samples::finite, bool shortLoss = false) {
  const Shape count = 2*rows*cols, other = 2*n*k;
  const bool mismatch = rows != n || cols != k;
  constexpr float pad = -777.F;
  F x(count+2, pad), y((count > other ? count : other)+2, pad);
  F drift(2*cols+2, pad);
  float loss = pad;
  for (Shape i = 0; i < count; ++i) x[i+1] = float(i%11+1);
  for (Shape i = 0; i < other; ++i) y[i] = float(i%13+3);
  if (!mismatch && count) {
    if (samples == Samples::contraction) {
      for (Shape i = 0; i < count; ++i) { x[i+1] = 10.F; y[i] = 3.F; }
    } else if (samples == Samples::exceptional) {
      constexpr float a[] = {-0.F, 0x1p-148F, 0.F, -3.F, -2.F, INFINITY, NAN, 1.F};
      constexpr float b[] = {2.F, 2.F, -0.F, 3.F, -0.F, 1.F, -1.F, INFINITY};
      for (Shape i = 0; i < count; ++i) { x[i+1] = a[i%8]; y[i] = b[i%8]; }
    } else if (rows == 3 && cols == 5) {
      // Column zero folds [2^24, 1, 1]. Column one separates the weights.
      for (Shape r = 0; r < rows; ++r) {
        x[1+r*cols] = 1.F;
        y[r*cols] = r ? 2.F : 4097.F;
      }
      x[2] = 1.F;
      y[1] = 5.F;
      // In the next three gaps, x-1 rounds back to x. The full sum
      // receives 2^-50 followed by two separate half-ulp contributions.
      x[3] = 0x1p25F;
      x[4] = x[5] = 0x1p37F;
      y[2] = y[3] = y[4] = 1.F;
    }
  }
  const F originalX = x, originalY = y;
  auto rw = m::Access::read_write;
  auto result = checked([&] {
    return pipeline({x.data()+1, {2,rows,cols}, count},
                    {y.data(), {2,n,k}, other},
                    {y.data()+1, {2,rows,cols}, count, rw},
                    {x.data()+1, {2,rows,cols}, count, rw},
                    {drift.data()+1, {2,cols}, 2*cols, rw},
                    one(&loss, shortLoss ? 0 : 1), rows, cols, n, k);
  });
  if (mismatch)
    failed(result, 5, m::Error::shape_mismatch, 4, 1, mapLine);
  else if (shortLoss)
    failed(result, 32, m::Error::insufficient_capacity, 23, 5, lossLine);
  else
    done(result, 34, 6);
  need(x.front()==pad && x.back()==pad && same(y.front(), originalY.front()) &&
       drift.front()==pad && drift.back()==pad, "alias or reduction canary");
  for (Shape i = count+1; i < y.size(); ++i) need(same(y[i], originalY[i]), "alias tail");
  for (Shape j = 0; j < (mismatch ? 1U : 4U); ++j) {
    auto o = result.observation(j);
    need(o.valid() && o.rank()==3 && o.extent(0)==2 && o.extent(1)==rows &&
         o.extent(2)==cols && (!count || o.data()), "tensor snapshot shape");
  }

  F columns(2*cols);
  float sum = 0.F, late = originalY[0];
  for (Shape i = 0; i < count; ++i) {
    const float a = originalX[i+1], b = originalY[i];
    need(same(result.observation(0).data()[i], a), "initial snapshot");
    if (mismatch) {
      need(same(y[i+1], a) && same(x[i+1], a), "early publication or later alias write");
      continue;
    }
    const float total = plus(a, b);
    const float forward = times(divide(a, total), b), reverse = times(a, divide(b, total));
    need(same(y[i+1], forward) && same(x[i+1], late), "forward output or shifted reread");
    y[i+1] = x[i+1] = pad;
    need(same(result.observation(1).data()[i], forward) &&
         same(result.observation(2).data()[i], reverse) &&
         same(result.observation(3).data()[i], late), "rounded weights or snapshot ownership");
    late = forward;
    const float gap = minus(a, b);
    const float delta = divide(gap, a);
    const Shape j = (i/(rows*cols))*cols + i%cols;
    columns[j] = plus(columns[j], times(delta, delta));
    const float decoded = times(divide(gap, b), b);
    const float error = divide(minus(b, minus(a, decoded)), a);
    sum = plus(sum, times(error, error));
  }
  if (mismatch) {
    for (float value : drift) need(value==pad, "fold after shape failure");
    need(loss==pad, "scalar publication after shape failure");
    return;
  }
  if (samples == Samples::finite && rows==3 && cols==5) {
    need(columns[0]==0x1p24F, "strided fold order control");
    need(sum==0x1p-50F, "row-major fold order control");
    need(std::bit_cast<unsigned>(result.observation(1).data()[1])==0x3f555556U &&
         std::bit_cast<unsigned>(result.observation(2).data()[1])==0x3f555555U,
         "distinct f32 weights");
  }
  // (7/3)*3 rounds to 7. A contracted 10-(7/3)*3 instead yields 3+2^-22.
  if (samples == Samples::contraction) need(same(sum, 0.F), "multiply-subtract control");
  auto o = result.observation(4);
  need(o.valid() && o.rank()==2 && o.extent(0)==2 && o.extent(1)==cols &&
       (!cols || o.data()), "column snapshot shape");
  for (Shape j = 0; j < columns.size(); ++j) {
    need(same(drift[j+1], columns[j]), "strided energy");
    drift[j+1] = pad;
    need(same(o.data()[j], columns[j]), "column snapshot ownership");
  }
  need(same(loss, shortLoss ? pad : sum), "round-trip loss or partial publication");
  loss = pad;
  if (!shortLoss) observed(result.observation(5), sum);
}

int main() {
  need(std::fesetenv(FE_DFL_ENV)==0, "oracle RNE");
  exercise(3, 5, 3, 5);
  exercise(1, 7, 1, 7, Samples::contraction);
  exercise(2, 4, 2, 4, Samples::exceptional);
  exercise(0, 5, 0, 5); // nonempty positive-zero seeds
  exercise(2, 0, 2, 0);
  exercise(3, 5, 5, 3, Samples::finite, true); // equal counts, two errors
  exercise(0, 5, 0, 4); // mismatch even on empty inputs
  exercise(3, 5, 3, 5, Samples::finite, true);
  std::puts("root maps passed");
}
