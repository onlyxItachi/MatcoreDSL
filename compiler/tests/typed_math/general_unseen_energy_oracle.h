// Append after general_unseen_energy.mdsl and strict_oracle.h. Keep physical
// line checks tied to the actual source calls, not compiler-generated sites.
#include <initializer_list>

static void tensor(const m::Observation &o, std::initializer_list<m::Shape> dims,
                   const F &values) {
  need(o.valid() && o.rank() == dims.size() && !o.rows() && !o.columns(), "owned tensor rank");
  unsigned axis = 0;
  for (auto n : dims) need(o.extent(axis++) == n, "owned tensor shape");
  for (unsigned i = 0; i < values.size(); ++i)
    need(o.data() && same(values[i],o.data()[i]), "owned tensor contents");
}

enum class Trial { normal, wrongK, wrongCenter, lateShort, destShort, cancel, noFma, tiny, exceptional };
static void exercise(Trial trial, bool alias, m::Shape b, m::Shape k, m::Shape h,
                     m::Shape w, m::Shape g, m::Shape c) {
  const auto wk = k + (trial == Trial::wrongK), cc = c + (trial == Trial::wrongCenter);
  const auto plane = h*w, features = g*c, points = b*plane;
  F x(points*k), filters(features*wk), centers(g*cc);
  for (unsigned i = 0; i < x.size(); ++i) x[i] = float(int(i%17)-8)/7.F;
  for (unsigned i = 0; i < filters.size(); ++i) filters[i] = float(int(i%11)-5)/3.F;
  for (unsigned i = 0; i < centers.size(); ++i) centers[i] = float(int(i%5)-2)/9.F;
  if (trial == Trial::cancel) {
    x = {0x1p24F, 1, -0x1p24F};
    filters = {1,1,1};
  } else if (trial == Trial::noFma) {
    x = {-1,0x1.000002p0F};
    filters = {1,0x1.fffffcp-1F}; // rounded product cancels -1, fused multiply-add does not
  } else if (trial == Trial::tiny) {
    x[0] = std::numeric_limits<float>::denorm_min();
    filters[0] = 1;
  } else if (trial == Trial::exceptional) {
    x[0] = std::numeric_limits<float>::infinity();
    x[1] = std::numeric_limits<float>::quiet_NaN();
    x[2] = -0.F;
  }
  F projected(points*features), distance(points*g);
  // X and Exposed start at element 2; Late may begin one element later,
  // Distances one earlier. Leave untouched guard cells at both ends.
  F cells(5+x.size()+projected.size()+distance.size()+centers.size(),-37);
  for (unsigned i = 0; i < x.size(); ++i) cells[2+i] = x[i];
  F expected = cells;
  if (trial != Trial::wrongK) {
    for (unsigned sample = 0; sample < b; ++sample)
      for (unsigned pixel = 0; pixel < plane; ++pixel)
        for (unsigned filter = 0; filter < features; ++filter) {
          float dot = 0;
          for (unsigned i = 0; i < k; ++i) {
            const float value = x[(sample*k+i)*plane+pixel];
            dot = plus(dot,times(value,filters[filter*k+i]));
          }
          const auto j = (sample*plane+pixel)*features+filter;
          projected[j] = expected[2+j] = dot;
        }
  }
  const bool success = trial != Trial::wrongK && trial != Trial::wrongCenter &&
                       trial != Trial::lateShort && trial != Trial::destShort;
  if (success) {
    for (unsigned j = 0; j < distance.size(); ++j) {
      float total = 0;
      for (unsigned i = 0; i < c; ++i) {
        const auto channel = (j%g)*c+i;
        const float center = alias ? expected[3+channel] : centers[channel];
        volatile float delta = projected[j*c+i]-center;
        total = plus(total,times(delta,delta));
      }
      distance[j] = std::sqrt(total);
    }
    for (unsigned i = 0; i < distance.size(); ++i) expected[1+i] = distance[i];
  }
  constexpr auto ro = m::Access::read_only, rw = m::Access::read_write;
  auto result = checked([&] {
    return pipeline({cells.data()+2,{b,k,h,w},x.size(),ro},
                    {filters.data(),{g,c,wk},filters.size(),ro},
                    {cells.data()+2,{b,h,w,g,c},projected.size(),rw},
                    {alias ? cells.data()+3 : centers.data(),{g,cc},
                     trial == Trial::lateShort ? 0 : centers.size(),ro},
                    {cells.data()+1,{b,h,w,g},success ? distance.size() : 0,rw},
                    b,k,h,w,g,c,wk,cc);
  });
  if (trial == Trial::wrongK) failed(result,3,m::Error::shape_mismatch,0,0,15);
  else if (trial == Trial::lateShort) failed(result,6,m::Error::insufficient_capacity,5,1,18);
  else if (trial == Trial::wrongCenter) failed(result,7,m::Error::shape_mismatch,5,1,19);
  else if (trial == Trial::destShort) failed(result,12,m::Error::insufficient_capacity,5,1,24);
  else {
    done(result,14,2);
    need(result.completed_effect_frontier() == 13,"final distance effect");
  }
  for (unsigned i = 0; i < cells.size(); ++i) {
    need(same(expected[i],cells[i]), "projection, distances, alias order or guard changed");
    cells[i] = 999;
  }
  if (trial != Trial::wrongK) tensor(result.observation(0),{b,h,w,g,c},projected);
  if (success) tensor(result.observation(1),{b,h,w,g},distance);
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV),"oracle RNE");
  for (auto trial : {Trial::normal,Trial::wrongK,Trial::wrongCenter,Trial::lateShort,Trial::destShort})
    exercise(trial,true,2,3,2,3,2,4);
  exercise(Trial::normal,false,1,5,3,1,3,2);
  exercise(Trial::normal,true,1,0,3,2,2,4);
  exercise(Trial::normal,false,2,3,1,2,2,0);
  exercise(Trial::normal,true,0,3,2,3,2,4);
  exercise(Trial::wrongK,true,0,3,2,3,2,4);
  exercise(Trial::wrongCenter,true,0,3,2,3,2,4);
  exercise(Trial::cancel,false,1,3,1,1,1,1);
  exercise(Trial::noFma,false,1,2,1,1,1,1);
  exercise(Trial::tiny,false,1,1,1,1,1,1);
  exercise(Trial::exceptional,true,1,4,2,3,2,3);
  std::puts("energy oracle passed");
}
