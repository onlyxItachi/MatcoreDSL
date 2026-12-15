// Append after general_unseen_fit.mdsl and strict_oracle.h. Derive results
// directly from a time series per (sample, pixel, channel), never from the
// compiler's broadcast maps, iteration scheme, types or runtime helpers.
enum class Trial { normal, zeroScale, tiny, negative, axisOrder, totalOrder, shortLoss, shortRms };
static void exercise(Trial trial, m::Shape b, m::Shape t, m::Shape h, m::Shape w, m::Shape c) {
  const auto grid = h*w, frame = grid*c, count = b*frame;
  F model(count*t), target(count*t), scale(grid), scores(count);
  for (unsigned i = 0; i < model.size(); ++i) {
    model[i] = float(int(i%31)-15)/7.F;
    target[i] = float(int(i%13)-6)/5.F;
  }
  for (unsigned i = 0; i < grid; ++i) scale[i] = float(1+i)/11.F;
  float weight = t ? float(t) : 1.F;
  if (trial == Trial::zeroScale) {
    scale[0] = 0;
    model[0] = target[0];
  } else if (trial == Trial::tiny) {
    model = {std::numeric_limits<float>::denorm_min(),0x1p-74F};
    target = {0,0};
    scale = {std::numeric_limits<float>::denorm_min(),1};
  } else if (trial == Trial::negative) {
    weight = -1; // sqrt(-0) must retain its sign; a negative argument yields NaN.
  } else if (trial == Trial::axisOrder || trial == Trial::totalOrder) {
    model = {trial == Trial::axisOrder ? 0x1p12F : 0x1p24F,1,1,1};
    target = {0,0,0,0};
    scale = {1};
    weight = 1;
  }
  float loss = 0;
  for (unsigned sample = 0; sample < b; ++sample)
    for (unsigned pixel = 0; pixel < grid; ++pixel)
      for (unsigned channel = 0; channel < c; ++channel) {
        float energy = 0;
        const auto j = pixel*c+channel;
        for (unsigned time = 0; time < t; ++time) {
          const auto i = (sample*t+time)*frame+j;
          volatile float residual = model[i]-target[i];
          volatile float normalized = residual/scale[pixel];
          energy = plus(energy,times(normalized,normalized));
        }
        volatile float mean = energy/weight;
        const float score = std::sqrt(mean);
        scores[sample*frame+j] = score;
        loss = plus(loss,score);
      }

  // The first output overwrites part of Model; Loss overwrites one score.
  // A failed Loss publication must leave every score and its snapshot intact.
  F cells(model.size()+count+5,-313);
  for (unsigned i = 0; i < model.size(); ++i) cells[i+1] = model[i];
  F expected = cells;
  const auto scalar = 2+count/2;
  const bool first = trial != Trial::shortRms;
  const bool last = first && trial != Trial::shortLoss;
  if (first) for (unsigned i = 0; i < count; ++i) expected[2+i] = scores[i];
  if (last) expected[scalar] = loss;
  constexpr auto ro = m::Access::read_only, rw = m::Access::read_write;
  auto result = checked([&] {
    return pipeline({cells.data()+1,{b,t,h,w,c},model.size(),ro},
                    {target.data(),{b,t,h,w,c},target.size(),ro},
                    {scale.data(),{h,w},scale.size(),ro},weight,
                    {cells.data()+2,{b,h,w,c},first ? count : 0,rw},
                    one(cells.data()+scalar,last ? 1 : 0),b,t,h,w,c);
  });
  if (!first) failed(result,11,m::Error::insufficient_capacity,0,0,23);
  else if (!last) failed(result,14,m::Error::insufficient_capacity,12,1,26);
  else {
    done(result,16,2);
    need(result.completed_effect_frontier() == 15,"final loss effect");
  }
  for (unsigned i = 0; i < cells.size(); ++i) {
    need(same(expected[i],cells[i]),"RMS, loss or surrounding storage changed");
    cells[i] = -777;
  }
  if (first) {
    auto held = result.observation(0);
    need(held.valid() && held.rank() == 4 && held.extent(0) == b && held.extent(1) == h &&
         held.extent(2) == w && held.extent(3) == c,"RMS observation shape");
    for (unsigned i = 0; i < count; ++i)
      need(held.data() && same(scores[i],held.data()[i]),"RMS observation bytes");
  }
  if (last) observed(result.observation(1),loss);
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV),"oracle RNE");
  for (auto trial : {Trial::normal,Trial::shortRms,Trial::shortLoss,Trial::zeroScale,Trial::negative})
    exercise(trial,2,5,3,2,4);
  exercise(Trial::normal,3,2,1,4,3);
  exercise(Trial::normal,2,0,1,2,4);
  exercise(Trial::normal,1,5,2,0,4);
  exercise(Trial::negative,1,0,2,1,3);
  exercise(Trial::tiny,1,1,1,2,1);
  exercise(Trial::axisOrder,1,4,1,1,1);
  exercise(Trial::totalOrder,1,1,1,1,4);
  std::puts("fit oracle passed");
}
