// Appended after strict_oracle.h, or built once against the installed SDK.
static float minus(float a, float b) { volatile float r = a - b; return r; }
static float divide(float a, float b) { volatile float r = a / b; return r; }

enum class Case { ordinary, order, rounding, exceptional, shortRead, wrongOutput };

static void exercise(Shape rows, Shape cols, Shape n, Shape k, Case test) {
  const Shape count = 2 * rows * cols;
  need(count == 2 * n * k, "fixture expects equal counts");
  const bool mismatch = rows != n || cols != k;
  const bool shortRead = test == Case::shortRead;
  const bool wrongOutput = test == Case::wrongOutput;
  constexpr float pad = -777.F;
  F data(2 * count + 2, pad), output(2 * cols + 2, pad);
  // The last X element is the first Y element. All three rank-three
  // publications write Y; the rank-zero input points at that shared cell.
  float *x = data.data() + 1, *y = x + (count ? count - 1 : 0);
  for (Shape i = 0; i < count; ++i) x[i] = float(i % 13 + 1);
  for (Shape i = 0; i < count; ++i) y[i] = float(i % 7 + 4);
  float gain = 0.5F;
  if (test == Case::order) {
    // Estimate[0] = 1. Relative[0] = 4096 overwrites that cell.
    x[0] = -2047.5F;
    y[0] = 2049.5F;
    x[cols] = x[2 * cols] = 0.F;
    y[cols] = y[2 * cols] = 2.F;
  } else if (test == Case::rounding) {
    // (1 + 2^-23) * (1 - 2^-23) rounds to one before the add.
    gain = 1.F - 0x1p-23F;
    x[1] = -1.F;
    y[1] = 0x1p-23F;
  } else if (test == Case::exceptional) {
    gain = 0.F;
    x[0] = -0.F;
    y[0] = -1.F;
    x[1] = 0x1p-149F;
    x[2] = NAN;
    y[3] = INFINITY;
  }

  const F original(x, x + count);
  F estimate(count), relative(count), energy(2 * cols, 0.F);
  for (Shape i = 0; i < count; ++i)
    estimate[i] = plus(x[i], times(minus(y[i], x[i]), gain));
  for (Shape i = 0; i < count; ++i) {
    const float delta = minus(y[i], x[i]);
    const float r = divide(minus(delta, estimate[0]), estimate[0]);
    relative[i] = r;
    const Shape j = i / (rows * cols) * cols + i % cols;
    energy[j] = plus(energy[j], times(r, r));
  }
  if (test == Case::order)
    need(energy[0] == 0x1p24F && relative[0] == 4096.F, "axis order witness");
  if (test == Case::rounding)
    need(same(estimate[1], 0.F) && std::fma(minus(y[1], x[1]), gain, x[1]) == -0x1p-46F,
         "multiply-add witness");
  if (test == Case::exceptional)
    need(same(estimate[0], -0.F) && estimate[1] == 0x1p-149F &&
         std::isnan(estimate[2]) && std::isnan(estimate[3]), "exceptional controls");

  const auto rw = m::Access::read_write;
  T sink{y, {2, rows, cols}, count, rw};
  M dst{output.data() + 1, {2, cols}, 2 * cols, rw};
  if (wrongOutput) dst = M{dst.data, {cols, 2}, 2 * cols, rw};
  auto result = checked([&] {
    return pipeline({x, {2, rows, cols}, count}, {y, {2, n, k}, count}, gain, sink,
                    {y, shortRead ? 0ULL : 1ULL}, sink, dst, rows, cols, n, k);
  });
  if (mismatch)
    failed(result, 5, m::Error::shape_mismatch, 4, 1, changeLine);
  else if (shortRead)
    failed(result, 10, m::Error::insufficient_capacity, 9, 2, nominalLine);
  else if (wrongOutput)
    failed(result, 21, m::Error::shape_mismatch, 15, 3, energyLine);
  else
    done(result, 23, 4);

  need(data.front() == pad && data.back() == pad && y[count] == pad &&
       output.front() == pad && output.back() == pad, "publication canary");
  const F &published = mismatch ? original : shortRead ? estimate : relative;
  for (Shape i = 0; i < count; ++i) {
    need(same(y[i], published[i]), "wrong last publication");
    if (i + 1 < count) need(same(x[i], original[i]), "stray write into X");
    y[i] = pad;
  }
  for (Shape j = 0; j < energy.size(); ++j) {
    need(same(dst.data[j], result ? energy[j] : pad), "energy or partial publish");
    dst.data[j] = pad;
  }
  const F *snapshots[] = {&original, &estimate, &relative, &energy};
  for (Shape j = 0; j < result.observation_count(); ++j) {
    auto o = result.observation(j);
    const F &expected = *snapshots[j];
    need(o.valid() && o.extent(0) == 2 && (expected.empty() || o.data()) &&
         (j == 3 ? o.rank() == 2 && o.extent(1) == cols
                 : o.rank() == 3 && o.extent(1) == rows && o.extent(2) == cols),
         "snapshot shape");
    for (Shape i = 0; i < expected.size(); ++i)
      need(same(o.data()[i], expected[i]), "snapshot value or ownership");
  }
}

int main() {
  need(std::fesetenv(FE_DFL_ENV) == 0, "oracle RNE");
  exercise(3, 5, 3, 5, Case::order);
  exercise(1, 7, 1, 7, Case::rounding);
  exercise(2, 4, 2, 4, Case::exceptional);
  exercise(0, 5, 0, 5, Case::ordinary);
  exercise(2, 0, 2, 0, Case::ordinary);
  exercise(3, 5, 5, 3, Case::shortRead); // shape failure must win
  exercise(0, 5, 0, 4, Case::ordinary);
  exercise(3, 5, 3, 5, Case::shortRead);
  exercise(3, 5, 3, 5, Case::wrongOutput);
  std::puts("scalar chains passed");
}
