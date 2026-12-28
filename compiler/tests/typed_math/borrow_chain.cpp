// Appended to the producer or compiled independently with its declaration
// and strict_oracle.h. All descriptors point into one overlapping array.
static void run(Shape rows, unsigned fault = 0, unsigned line = 0) {
  const Shape n = 2*rows, k = rows + (fault == 16);
  F data(n+4);
  for (Shape i=0; i<data.size(); ++i)
    data[i] = float(int(i*7%13)-5)/3.F;
  const float gain = 0.625F;
  F expected = data, frame(n), columns(2);
  float score = 0.F;
  for (Shape i=0; i<n; ++i) {
    const float old = data[i+2];
    const float dx = plus(data[i],-old), dy = plus(old,-data[i+1]);
    const float sum = plus(times(dx,old),times(dy,data[i+1]));
    const float now = plus(times(plus(sum,-old),gain),old);
    expected[i+2] = frame[i] = now;
    const float residual = plus(old,-times(plus(old,-now),now));
    columns[i%2] = plus(columns[i%2],residual);
    const float twice = plus(now,now);
    score = plus(score,times(twice,twice));
  }
  if (!fault || fault == 26) {
    expected[2] = columns[0];
    expected[3] = fault ? columns[1] : score;
  }

  const auto rw = m::Access::read_write;
  float *p = data.data(), *q = p+2;
  auto result = checked([&] {
    return pipeline({p,{rows,2},n},{p+1,{rows,2},n},{q,{rows,2},n},
                    {q,{rows,2},n,rw},{q,{k,2},fault == 15 ? 0 : 2*k},
                    vec(q,2,fault && fault <= 24 ? 1 : 2),one(q+1,fault ? 0 : 1),
                    gain,rows,k);
  });
  // A later bad publication must not preempt the read or first map guard.
  if (fault) {
    const unsigned effects = fault == 26 ? 2 : 1;
    failed(result,fault,fault == 16 ? m::Error::shape_mismatch : m::Error::insufficient_capacity,
           effects == 2 ? 25 : 14,effects,line);
  } else {
    done(result,28,3);
    need(result.completed_effect_frontier() == 27,"last score observation");
  }
  for (Shape i=0; i<data.size(); ++i) {
    need(same(data[i],expected[i]),"overlapping publication or input write");
    data[i] = -99.F;
  }
  auto first = result.observation(0);
  need(first.valid() && first.rank()==2 && first.extent(0)==rows && first.extent(1)==2,
       "wrong frame shape");
  for (Shape i=0; i<n; ++i)
    need(first.data() && same(first.data()[i],frame[i]),"wrong frame snapshot");
  if (result.observation_count() >= 2) {
    auto second = result.observation(1);
    need(second.valid() && second.rank()==1 && second.extent(0)==2 && second.data() &&
         same(second.data()[0],columns[0]) && same(second.data()[1],columns[1]),"wrong axis fold");
  }
  if (!fault) observed(result.observation(2),score);
}

int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"oracle RNE");
  run(0);
  run(5);
  run(5,15,readLine);
  run(5,16,changeLine);
  run(5,24,columnsLine);
  run(5,26,scoreLine);
  std::puts("borrowed chain oracle passed");
}
