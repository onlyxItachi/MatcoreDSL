// No SDK headers or calls. Compile as a separate strict f32 translation unit.
#include <cstddef>
#include <limits>
#include <vector>

#pragma STDC FENV_ACCESS ON
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

std::vector<float> drag_reference(const float *speeds, const float *belt,
                                  std::size_t trials, std::size_t stations,
                                  std::size_t ticks, std::size_t rotors, float gain) {
  std::vector<float> work;
  for (std::size_t trial = 0; trial < trials; ++trial) {
    for (std::size_t station = 0; station < stations; ++station) {
      for (std::size_t rotor = 0; rotor < rotors; ++rotor) {
        float sum = 0.0f;
        for (std::size_t tick = 0; tick < ticks; ++tick) {
          const auto row = (trial * stations + station) * ticks + tick;
          const float v = speeds[row * rotors + rotor];
          const float slip = v - belt[station * ticks + tick];
          const float power = slip * v;
          const float energy = power * gain;
          sum = sum + energy;
        }
        work.push_back(sum);
      }
    }
  }
  return work;
}

float balance_reference(float reserve, float draw) { return reserve - draw; }
