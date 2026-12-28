// Appended after strict_oracle.h, also used as an ordinary SDK caller.
static float difference(float a, float b) { volatile float r = a - b; return r; }
static float quotient(float a, float b) { volatile float r = a / b; return r; }

enum class Trial { ordinary, order, rounding, exceptional, shortScale, shortFinal };

static void exercise(Shape b, Shape n, Shape k, Shape h, Shape w, Trial trial = Trial::ordinary) {
  constexpr auto rw = m::Access::read_write;
  constexpr float pad = -887.F, gain = 2.F;
  const Shape count = b * n * k;
  const bool badScale = trial == Trial::shortScale, badShape = h != n || w != k;
  const bool badFinal = trial == Trial::shortFinal;
  F x(count), backing(count + h * w + 2, pad), middle(b * k + 2, pad), last(count + 2, pad);
  float *work = backing.data() + 1;
  for (Shape i = 0; i < count; ++i) x[i] = float(i % 19 + 1);
  for (Shape i = 0; i < h * w; ++i) work[i] = float(int(i % 17) - 8) * 0.125F;
  if (trial == Trial::order) {
    // The first column sums [2^24, 1, 1] in row order.
    work[0] = 1.F - 0x1p-24F;
    work[k] = work[2 * k] = 0.F;
  } else if (trial == Trial::rounding) {
    // The products in column one round separately to +1 and -1.
    x[0] = 1.F - 0x1p-23F;
    x[1] = x[k + 1] = 1.F;
    work[1] = 0x1p-23F;
    work[k + 1] = 2.F - 0x1p-23F;
  } else if (trial == Trial::exceptional) {
    x[1] = -0.F; work[1] = 0.F;
    x[2] = 0x1p-148F; work[2] = 0.F;
    x[3] = INFINITY; work[4] = NAN;
  }

  // V is sampled before publication, Scale after it, from the same cell.
  const F original = x, v(work, work + h * w);
  F fold(b * k, 0.F), adjusted(count), final(count);
  if (!badScale && !badShape) {
    for (Shape batch = 0; batch < b; ++batch)
      for (Shape col = 0; col < k; ++col)
        for (Shape row = 0; row < n; ++row) {
          const Shape i = (batch * n + row) * k + col, j = batch * k + col;
          const float y = v[row * k + col], d = difference(x[i], y);
          fold[j] = plus(fold[j], times(quotient(x[i], d), x[0]));
          adjusted[i] = quotient(d, gain);
          final[i] = times(quotient(y, d), x[0]);
        }
  }
  if (trial == Trial::order)
    need(fold[0] == 0x1p24F && final[0] == 0x1p24F - 1.F, "axis or root discriminator");
  if (trial == Trial::rounding)
    need(same(fold[1], 0.F) && std::fma(-1.F - 0x1p-23F, x[0], 1.F) == 0x1p-46F,
         "rounded multiply before ordered addition");
  if (trial == Trial::exceptional)
    need(same(adjusted[1], -0.F) && adjusted[2] == 0x1p-149F &&
         std::isnan(final[1]) && std::isnan(final[4]), "exceptional controls");

  auto result = checked([&] {
    return pipeline({x.data(), {b,n,k}, count}, {work, {h,w}, h*w},
                    {work, badScale ? 0ULL : 1ULL}, gain, {work, {b,n,k}, count, rw},
                    {middle.data()+1, {b,k}, b*k, rw},
                    {last.data()+1, {b,n,k}, badFinal ? 0ULL : count, rw}, b,n,k,h,w);
  });
  if (badScale) failed(result, 5, m::Error::insufficient_capacity, 4, 1, sampleLine);
  else if (badShape) failed(result, 6, m::Error::shape_mismatch, 4, 1, projectLine);
  else if (badFinal) failed(result, 22, m::Error::insufficient_capacity, 17, 3, finalLine);
  else done(result, 24, 4);

  const bool prefix = badScale || badShape;
  need(backing.front() == pad && middle.front() == pad && middle.back() == pad &&
       last.front() == pad && last.back() == pad, "publication canary");
  for (Shape i = count; i <= count + h*w; ++i)
    need(same(work[i], i < h*w ? v[i] : pad), "write past Work");
  for (Shape i = 0; i < count; ++i) {
    need(same(x[i], original[i]) && same(work[i], prefix ? original[i] : adjusted[i]) &&
         same(last[i+1], result.ok() ? final[i] : pad), "cube output or failure prefix");
    work[i] = last[i+1] = pad;
  }
  for (Shape i = 0; i < b*k; ++i) {
    need(same(middle[i+1], prefix ? pad : fold[i]), "middle sum or partial publication");
    middle[i+1] = pad;
  }
  const F *snapshots[] = {&original, &fold, &adjusted, &final};
  for (Shape j = 0; j < result.observation_count(); ++j) {
    auto o = result.observation(j);
    const F &expected = *snapshots[j];
    need(o.valid() && o.extent(0) == b && (o.data() || expected.empty()) &&
         (j == 1 ? o.rank() == 2 && o.extent(1) == k
                 : o.rank() == 3 && o.extent(1) == n && o.extent(2) == k),
         "observation shape");
    for (Shape i = 0; i < expected.size(); ++i)
      need(same(o.data()[i], expected[i]), "owned observation");
  }
}

int main() {
  need(std::fesetenv(FE_DFL_ENV) == 0, "oracle RNE");
  exercise(2, 3, 5, 3, 5, Trial::order);
  exercise(3, 2, 4, 2, 4, Trial::rounding);
  exercise(2, 3, 5, 3, 5, Trial::exceptional);
  exercise(3, 3, 3, 3, 3);
  exercise(2, 0, 5, 0, 5);
  exercise(0, 3, 5, 3, 5);
  exercise(2, 3, 5, 5, 3, Trial::shortScale);
  exercise(2, 3, 5, 5, 3, Trial::shortFinal);
  exercise(2, 0, 5, 0, 4);
  exercise(2, 3, 5, 3, 5, Trial::shortFinal);
  std::puts("mixed runs passed");
}
