// Standalone LibTorch host. The producer contains no ATen calls, and the
// independent ATen path below never substitutes for a rejected MDSLC call.
#include "producer.h"

#include <ATen/Parallel.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/mse_loss.h>
#include <ATen/ops/zeros.h>
#include <c10/core/InferenceMode.h>
#include <torch/headeronly/version.h>

#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

static_assert(TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 12 &&
              TORCH_VERSION_PATCH == 0, "fixture targets the pinned 2.12.0 CPU build");

namespace {
namespace m = matcore::mdsl;
using at::Tensor;
using Shape = m::Shape;

void require(bool ok, const char *reason) {
  if (!ok) throw std::runtime_error(reason);
}

enum class Refusal { none, reduction, undefined, device, grad, dtype, layout, rank, shape };
struct Checked {
  Refusal refusal;
  Tensor output;
};

Refusal checkOperand(const Tensor &t) {
  if (!t.defined()) return Refusal::undefined;
  if (!t.device().is_cpu()) return Refusal::device;
  if (t.requires_grad()) return Refusal::grad;
  if (t.scalar_type() != at::kFloat) return Refusal::dtype;
  if (t.is_nested() || t.layout() != at::kStrided || !t.has_storage() ||
      t.is_conj() || t.is_neg() || t.has_names() || !t.is_contiguous())
    return Refusal::layout;
  if (t.dim() != 4) return Refusal::rank;
  return Refusal::none;
}

// Inference-only, synchronous, functional output. No contiguous(), casts,
// broadcasting, copies to CPU, or implicit choice of a reduction.
Checked checkedMse(const Tensor &x, const Tensor &target, std::int64_t reduction) {
  if (reduction != at::Reduction::None) return {Refusal::reduction, {}};
  for (const auto *operand : {&x, &target}) {
    const auto refusal = checkOperand(*operand);
    if (refusal != Refusal::none) return {refusal, {}};
  }
  if (x.sizes() != target.sizes()) return {Refusal::shape, {}};

  // The host-view contract requires initialized float objects even for a
  // publication destination. The input descriptors borrow read-only bytes;
  // do not request mutable storage (which can trigger copy-on-write).
  auto output = at::zeros(x.sizes(), at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
  const auto n = Shape(x.size(0)), c = Shape(x.size(1));
  const auto h = Shape(x.size(2)), w = Shape(x.size(3));
  const auto readOnly = [&](const Tensor &t) {
    return m::tensor_view<float, 4>{const_cast<float *>(t.const_data_ptr<float>()),
                                   {n, c, h, w}, Shape(t.numel()), m::Access::read_only};
  };
  const auto result = pipeline(readOnly(x), readOnly(target),
                               {output.mutable_data_ptr<float>(), {n, c, h, w},
                                Shape(output.numel()), m::Access::read_write},
                               n, c, h, w);
  require(result.ok(), result.message());
  require(result.completed_frontier() == 6 && result.completed_effect_frontier() == 5 &&
          result.publication_count() == 1 && result.observation_count() == 0,
          "wrong MDSLC completion prefix");
  return {Refusal::none, std::move(output)};
}

// Serial, separately rounded f32 arithmetic; never read a result from either
// implementation when computing this reference.
float oracle(float x, float target) {
  volatile float residual = x - target;
  volatile float squared = residual * residual;
  return squared;
}

bool same(float a, float b) {
  return std::isnan(a) ? std::isnan(b) :
      std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

std::vector<float> snapshot(const Tensor &t) {
  std::vector<float> bytes(t.numel());
  if (!bytes.empty())
    std::memcpy(bytes.data(), t.const_data_ptr<float>(), bytes.size() * sizeof(float));
  return bytes;
}

void compare(const Tensor &x, const Tensor &target) {
  const auto a = snapshot(x), b = snapshot(target);
  const auto checked = checkedMse(x, target, at::Reduction::None);
  require(checked.refusal == Refusal::none, "valid case refused");
  const auto native = at::mse_loss(x, target, at::Reduction::None);
  for (const Tensor *output : {&checked.output, &native}) {
    require(checkOperand(*output) == Refusal::none && output->sizes() == x.sizes(),
            "wrong result dtype, device, layout, rank or shape");
    require(!output->is_alias_of(x) && !output->is_alias_of(target), "output aliases input");
  }
  if (a.empty()) return;
  const auto *actual = checked.output.const_data_ptr<float>();
  const auto *aten = native.const_data_ptr<float>();
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float expected = oracle(a[i], b[i]);
    require(same(expected, aten[i]), "ATen differs from f32 reference");
    require(same(expected, actual[i]), "MDSLC differs from f32 reference");
  }
  const auto bytes = a.size() * sizeof(float);
  require(!std::memcmp(a.data(), x.const_data_ptr<float>(), bytes) &&
          !std::memcmp(b.data(), target.const_data_ptr<float>(), bytes), "input was mutated");
}

void testRefusals() {
  const auto options = at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
  const auto x = at::empty({1, 2, 3, 4}, options);
  auto reject = [&](const Tensor &y, Refusal expected, std::int64_t reduction = at::Reduction::None) {
    const auto result = checkedMse(x, y, reduction);
    require(result.refusal == expected && !result.output.defined(), "wrong contract refusal");
  };
  reject({}, Refusal::undefined);
  reject(at::empty(x.sizes(), options.device(at::kMeta)), Refusal::device);
  reject(at::empty(x.sizes(), options.dtype(at::kDouble)), Refusal::dtype);
  reject(at::empty({1, 2, 4, 3}, options).transpose(2, 3), Refusal::layout);
  reject(at::empty({2, 3, 4}, options), Refusal::rank);
  reject(at::empty({1, 1, 3, 4}, options), Refusal::shape); // ATen would broadcast
  reject(at::empty(x.sizes(), options).set_requires_grad(true), Refusal::grad);
  reject(x, Refusal::reduction, at::Reduction::Mean);
  reject(x, Refusal::reduction, at::Reduction::Sum);
}

void testResults() {
  c10::InferenceMode inference;
  const auto options = at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
  auto input = at::empty({2, 3, 5, 7}, options);
  auto target = at::empty(input.sizes(), options);
  auto *x = input.mutable_data_ptr<float>();
  auto *y = target.mutable_data_ptr<float>();
  for (std::int64_t i = 0; i < input.numel(); ++i) {
    x[i] = float(i % 31 - 15) / 13.F;
    y[i] = float(i % 17 - 8) / 7.F;
  }
  compare(input, target);
  x[0] = -0.F;
  y[0] = 0.F;
  x[1] = 0x1p-74F; // square is subnormal
  y[1] = 0.F;
  x[2] = std::numeric_limits<float>::max();
  x[3] = std::numeric_limits<float>::infinity();
  x[4] = y[4] = -std::numeric_limits<float>::infinity();
  y[5] = std::numeric_limits<float>::quiet_NaN();
  compare(input, target);
  compare(input, input);
  compare(at::empty({2, 0, 3, 4}, options), at::empty({2, 0, 3, 4}, options));

  // Two contiguous inputs share storage, with a one-element shift.
  auto base = at::empty({38}, options);
  auto *values = base.mutable_data_ptr<float>();
  for (int i = 0; i < 38; ++i) values[i] = float(i * i - 3 * i) / 5.F;
  const auto left = base.narrow(0, 0, 37).view({1, 1, 1, 37});
  const auto right = base.narrow(0, 1, 37).view({1, 1, 1, 37});
  require(left.is_alias_of(right) && right.storage_offset() == 1, "missing alias control");
  compare(left, right);
}
} // namespace

int main() {
  try {
    at::set_num_threads(1);
    require(std::fesetenv(FE_DFL_ENV) == 0, "cannot initialize strict reference environment");
    testRefusals();
    testResults();
    std::puts("aten_mse: 5 comparisons, 9 refusals passed");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "aten_mse: %s\n", e.what());
    return 1;
  }
}
