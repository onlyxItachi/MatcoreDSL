// Optional Linux CPU comparison for attention_residuals.mdsl. Issue its
// region alone twice as --shared-region, changing only the name and using
// --optimization reuse-last-use for recycle. With absolute SDK and DSO paths:
// clang++-21 -std=c++20 -O3 -fno-fast-math -ffp-contract=off -fno-lto -I"$sdk/include" attention_compare.cpp -L"$dir" -Wl,-rpath,"$dir" -lhistory -lrecycle -lm -o "$dir/attention_compare"
// taskset -c "$allowed_cpu" "$dir/attention_compare"
#include <matcore/region.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sched.h>
#include <vector>

namespace m = matcore::mdsl;
using m::Shape;
using History = m::tensor_view<float, 4>;
using Vector = m::tensor_view<float, 1>;
using Output = m::tensor_view<float, 3>;
m::Result history(History, Vector, Vector, Output, Shape, Shape, Shape, Shape,
                  float, float) noexcept;
decltype(history) recycle;

namespace {
using Floats = std::vector<float>;
constexpr float epsilon = 1.0e-5F;

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "invalid comparison: %s\n", message);
  std::exit(EXIT_FAILURE);
}

// The two fixed cells have at most eight sources. The direct loop assumes
// valid disjoint buffers and default FP state. It writes the output and a
// preallocated snapshot, without the regions' checks or memory ownership.
[[gnu::noinline]] void native(const float *__restrict v, const float *__restrict gain,
                              const float *__restrict query, float *__restrict out,
                              float *__restrict snapshot, Shape sources,
                              Shape tokens, Shape width) {
  const auto stride = tokens * width;
  for (Shape token = 0; token < tokens; ++token) {
    float scores[8];
    float peak = -std::numeric_limits<float>::infinity();
    for (Shape i = 0; i < sources; ++i) {
      const auto *row = v + i * stride + token * width;
      float squares = 0;
      for (Shape j = 0; j < width; ++j) squares += row[j] * row[j];
      const float rms = std::sqrt(squares / float(width) + epsilon);
      float score = 0;
      for (Shape j = 0; j < width; ++j)
        score += (row[j] / rms * gain[j]) * query[j];
      scores[i] = score;
      // Ordered maximum: propagate NaN; prefer +0 over -0.
      if (std::isnan(score) || score > peak || (score == peak && std::signbit(peak)))
        peak = score;
    }
    float mass = 0;
    for (Shape i = 0; i < sources; ++i) {
      scores[i] = ::expf(scores[i] - peak);
      mass += scores[i];
    }
    auto *dst = out + token * width;
    std::fill_n(dst, width, 0.0F);
    for (Shape i = 0; i < sources; ++i) {
      const auto *row = v + i * stride + token * width;
      const float weight = scores[i] / mass;
      for (Shape j = 0; j < width; ++j) dst[j] += weight * row[j];
    }
  }
  std::memcpy(snapshot, out, stride * sizeof(float));
}

// Untimed independent source-major oracle for these finite, bounded inputs.
// Evaluate in double, explicitly rounding each operation back to binary32.
// The exponential is defined by the same host expf as the source profile.
Floats oracle(const Floats &v, const Floats &gain, const Floats &q, Shape sources,
              Shape tokens, Shape width) {
  Floats scores(sources * tokens), mass(tokens), output(tokens * width);
  Floats peak(tokens, -std::numeric_limits<float>::infinity());
  for (Shape row = 0; row < scores.size(); ++row) {
    float norm = 0;
    for (Shape j = 0; j < width; ++j) {
      const double x = v[row * width + j];
      norm = float(double(norm) + float(x * x));
    }
    const float mean = float(double(norm) / width);
    const float regularized = float(double(mean) + epsilon);
    const float rms = float(std::sqrt(double(regularized)));
    for (Shape j = 0; j < width; ++j) {
      const float unit = float(double(v[row * width + j]) / rms);
      const float key = float(double(unit) * gain[j]);
      const float term = float(double(key) * q[j]);
      scores[row] = float(double(scores[row]) + term);
    }
    const auto token = row % tokens;
    peak[token] = std::fmax(peak[token], scores[row]);
  }
  for (Shape row = 0; row < scores.size(); ++row) {
    const auto token = row % tokens;
    scores[row] = ::expf(float(double(scores[row]) - peak[token]));
    mass[token] = float(double(mass[token]) + scores[row]);
  }
  for (Shape k = 0; k < output.size(); ++k) {
    for (Shape i = 0; i < sources; ++i) {
      const auto token = k / width;
      const float weight = float(double(scores[i * tokens + token]) / mass[token]);
      const float term = float(double(weight) * v[i * output.size() + k]);
      output[k] = float(double(output[k]) + term);
    }
    if (!std::isfinite(output[k])) fail("nonfinite oracle");
  }
  return output;
}

void measure(Shape s, Shape b, Shape t, Shape d, int iterations) {
  const auto count = b * t * d;
  Floats v(s * count), gain(d), q(d), out(count), snapshot(count);
  for (Shape i = 0; i < v.size(); ++i) v[i] = float(int(i % 41) - 18) / 11.F;
  for (Shape j = 0; j < d; ++j) {
    gain[j] = float(j % 7 + 3) / 6.F;
    q[j] = float(int(j % 5) - 2) / 3.F;
  }
  const auto originalV = v, originalGain = gain, originalQ = q;
  const auto expected = oracle(v, gain, q, s, b * t, d);
  const History values{v.data(), {s, b, t, d}, v.size()};
  const Vector scale{gain.data(), {d}, d}, query{q.data(), {d}, d};
  const Output output{out.data(), {b, t, d}, count, m::Access::read_write};

  auto expect = [&](const float *data, const char *what) {
    if (!data || std::memcmp(data, expected.data(), count * sizeof(float))) fail(what);
  };
  auto checkBuffers = [&] {
    expect(out.data(), "publication bits");
    if (std::memcmp(v.data(), originalV.data(), v.size() * sizeof(float)) ||
        std::memcmp(gain.data(), originalGain.data(), d * sizeof(float)) ||
        std::memcmp(q.data(), originalQ.data(), d * sizeof(float)))
      fail("changed input");
  };
  auto reset = [&] {
    std::fill(out.begin(), out.end(), -709.F);
    std::fill(snapshot.begin(), snapshot.end(), -709.F);
  };
  auto direct = [&] {
    native(values.data, scale.data, query.data, output.data, snapshot.data(), s, b * t, d);
  };
  auto issued = [&](auto entry, bool inspect) {
    const auto r = entry(values, scale, query, output, s, b, t, d, float(d), epsilon);
    if (!r.ok()) fail(r.message());
    if (inspect) {
      if (r.completed_frontier() != 26 || r.completed_effect_frontier() != 25 ||
          r.publication_count() != 1 || r.observation_count() != 1)
        fail("completion prefix");
      const auto obs = r.observation(0);
      if (!obs.valid() || obs.rank() != 3 || obs.extent(0) != b ||
          obs.extent(1) != t || obs.extent(2) != d)
        fail("observation shape");
      checkBuffers();
      std::fill(out.begin(), out.end(), -709.F);
      expect(obs.data(), "owning observation bits");
    }
  };
  auto verify = [&] {
    reset();
    direct();
    checkBuffers();
    expect(snapshot.data(), "native snapshot bits");
    for (auto entry : {&history, &recycle}) {
      reset();
      issued(entry, true);
    }
  };

  // Repeated warm calls, including the regions' checks, allocation, snapshot,
  // status test and Result destruction. No caller allocation or I/O is timed.
  auto batch = [&](auto invoke, int reps) {
    using Clock = std::chrono::steady_clock;
    reset();
    const auto start = Clock::now();
    for (int i = 0; i < reps; ++i) {
      asm volatile("" : : "r"(values.data), "r"(scale.data), "r"(query.data) : "memory");
      invoke();
      asm volatile("" : : "r"(output.data), "r"(snapshot.data()) : "memory");
    }
    const auto stop = Clock::now();
    checkBuffers();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
  };
  auto fresh = [&] { issued(history, false); };
  auto reuse = [&] { issued(recycle, false); };
  verify();
  batch(direct, iterations / 8);
  batch(fresh, iterations / 8);
  batch(reuse, iterations / 8);
  struct Trial {
    long long n, h, r;
  };
  std::array<Trial, 8> trials;
  for (unsigned i = 0; i < trials.size(); ++i) {
    auto &row = trials[i];
    if (i % 2 == 0) {
      row.n = batch(direct, iterations);
      row.h = batch(fresh, iterations);
      row.r = batch(reuse, iterations);
    } else {
      row.r = batch(reuse, iterations);
      row.h = batch(fresh, iterations);
      row.n = batch(direct, iterations);
    }
  }
  verify();
  for (unsigned i = 0; i < trials.size(); ++i) {
    const auto [n, h, r] = trials[i];
    std::printf("%llux%llux%llux%llu,%d,%u,%s,%lld,%lld,%lld,PASS\n",
                s, b, t, d, iterations, i + 1, i % 2 ? "RHN" : "NHR", n, h, r);
  }
}
} // namespace

int main() {
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0 || CPU_COUNT(&cpus) != 1)
    fail("pin to one allowed CPU with taskset -c");
  if (std::fesetenv(FE_DFL_ENV) != 0) fail("default FP environment");
  std::fprintf(stderr, "CPU %d; N=unchecked native + snapshot, H=history, R=recycle; "
                       "batch wall time, PASS checks correctness only\n", sched_getcpu());
  std::puts("shape,iterations,trial,order,native_ns,history_ns,recycle_ns,check");
  measure(4, 1, 8, 32, 2048);
  measure(8, 2, 32, 64, 64);
}
