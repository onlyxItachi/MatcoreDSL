#ifndef MATCORE_EXPERIMENTAL_REGION_H
#define MATCORE_EXPERIMENTAL_REGION_H

// Experimental C++-hosted mathematical regions. Source and ABI may evolve.
// An MDSLC-compiled function returns a checked result; ordinary C++ callers
// need no compiler internals. The intrinsics below have no runtime fallback.
#include <matcore/detail/region_storage.h>

#ifdef MATCORE_REGION
#error "MATCORE_REGION must be defined only by the canonical Matcore header"
#endif
#if defined(__clang__)
#define MATCORE_REGION [[clang::annotate("matcore.experimental.region.v1")]]
#else
#define MATCORE_REGION
#endif

namespace matcore::mdsl {
using Shape = unsigned long long;
using Access = mdslc::runtime::closed_host_v1::Access;
using Error = mdslc::runtime::closed_host_v1::Code;
enum class Numerics { strict_f32, reassociate_f32 };
enum class Orientation { normal, transpose };

// External resource descriptor, not an allocation or a proof of disjointness.
// The caller owns valid, initialized float objects and lifetime/race freedom.
struct Storage {
  float *data = nullptr;
  Shape rows = 0;
  Shape columns = 0;
  Shape capacity_elements = 0;
  Access access = Access::read_only;
};

// Source-only immutable mathematical value. No buffer ownership, operator
// overloading, expression templates, or executable proxy representation.
struct Value { Value() = delete; };

// Explicit dense host view and immutable, source-only mathematical value.
// Only the concrete overloads below are admitted; naming a specialization
// does not qualify an element type/rank, layout, or executable backend.
template<class T, unsigned Rank> struct tensor_view {
  static_assert(Rank > 0, "only the explicit f32 specialization admits rank zero");
  T *data = nullptr;
  Shape extents[Rank] = {};
  Shape capacity_elements = 0;
  Access access = Access::read_only;
};
// A one-element external resource, not an SSA scalar. Rank zero has no axes.
template<> struct tensor_view<float,0> {
  float *data = nullptr;
  Shape capacity_elements = 0;
  Access access = Access::read_only;
};
template<class T, unsigned Rank> struct tensor_value { tensor_value() = delete; };

struct SourceLocation {
  const char *file = nullptr;
  unsigned int line = 0;
  unsigned int column = 0;
};

class Observation {
public:
  Observation() noexcept = default;
  Observation(const Observation &) noexcept;
  Observation &operator=(const Observation &) noexcept;
  Observation(Observation &&) noexcept;
  Observation &operator=(Observation &&) noexcept;
  ~Observation() noexcept;
  bool valid() const noexcept;
  Shape rank() const noexcept;
  Shape extent(Shape axis) const noexcept;
  Shape rows() const noexcept;
  Shape columns() const noexcept;
  const float *data() const noexcept;
private:
  friend class Result;
  Observation(mdslc::runtime::closed_host_v1::ObservationBlock *, Shape) noexcept;
  mdslc::runtime::closed_host_v1::ObservationBlock *block_ = nullptr;
  Shape index_ = 0;
};

// Owning observations survive the invocation and later resource mutations.
// Moving a Result and transferring it from the adapter allocate no storage.
// Observation pointers are read-only and valid while an owning handle lives.
class [[nodiscard]] Result {
public:
  Result() = delete;
  Result(const Result &) = delete;
  Result &operator=(const Result &) = delete;
  Result(Result &&other) noexcept;
  Result &operator=(Result &&other) noexcept;
  ~Result() noexcept;
  bool ok() const noexcept { return status_.code == Error::ok && status_.completed; }
  explicit operator bool() const noexcept { return ok(); }
  Error error() const noexcept { return status_.code; }
  SourceLocation failure_location() const noexcept { return failure_; }
  const char *message() const noexcept {
    return mdslc::runtime::closed_host_v1::message(status_.code);
  }
  Shape publication_count() const noexcept { return status_.publications; }
  Shape observation_count() const noexcept;
  Observation observation(Shape index) const noexcept;
  // Diagnostic execution frontiers are compiler-issued, never source inputs.
  Shape failed_frontier() const noexcept { return status_.failed_frontier; }
  Shape completed_frontier() const noexcept { return status_.completed_frontier; }
  Shape completed_effect_frontier() const noexcept {
    return status_.completed_effect_frontier;
  }
private:
  friend mdslc::runtime::closed_host_v1::Session;
  Result(mdslc::runtime::closed_host_v1::Status status,
         mdslc::runtime::closed_host_v1::ObservationBlock *observations,
         SourceLocation failure) noexcept
      : status_(status), observations_(observations), failure_(failure) {}
  mdslc::runtime::closed_host_v1::Status status_;
  mdslc::runtime::closed_host_v1::ObservationBlock *observations_ = nullptr;
  SourceLocation failure_;
};

#if defined(__clang__)
// Snapshot one external f32 object at this checked read frontier. The scalar
// result preserves the object's bits and does not alias the view.
[[clang::annotate("matcore.experimental.read.v1")]]
float read(tensor_view<float,0>) noexcept;
[[clang::annotate("matcore.experimental.read.v1")]]
tensor_value<float,3> read(tensor_view<float,3>, Shape, Shape, Shape) noexcept;
[[clang::annotate("matcore.experimental.read.v1")]]
Value read(Storage, Shape, Shape) noexcept;
// A dense rank-two view uses the same immutable matrix Value as Storage.
// Requested rows and columns remain explicit and checked at the read site.
[[clang::annotate("matcore.experimental.read.v1")]]
Value read(tensor_view<float,2>, Shape, Shape) noexcept;
[[clang::annotate("matcore.experimental.read.v1")]]
tensor_value<float,1> read(tensor_view<float,1>, Shape) noexcept;
[[clang::annotate("matcore.experimental.gemm.v1")]]
Value gemm(Value, Value, Numerics) noexcept;
[[clang::annotate("matcore.experimental.gemv.v1")]]
tensor_value<float,1> gemv(Value, tensor_value<float,1>, Orientation, Numerics) noexcept;
// Dense maps preserve every logical axis. Only an f32 RHS may be projected
// across the domain; two tensor operands require equal extents on every axis.
[[clang::annotate("matcore.experimental.add.v1")]]
Value add(Value, Value, Numerics) noexcept;
[[clang::annotate("matcore.experimental.add.v1")]]
Value add(Value, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
Value mul(Value, Value, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
Value mul(Value, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.sum.v1")]]
float sum(Value, Numerics) noexcept;
[[clang::annotate("matcore.experimental.add.v1")]]
tensor_value<float,3> add(tensor_value<float,3>, tensor_value<float,3>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.add.v1")]]
tensor_value<float,3> add(tensor_value<float,3>, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
tensor_value<float,3> mul(tensor_value<float,3>, tensor_value<float,3>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
tensor_value<float,3> mul(tensor_value<float,3>, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.add.v1")]]
tensor_value<float,1> add(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.add.v1")]]
tensor_value<float,1> add(tensor_value<float,1>, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
tensor_value<float,1> mul(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
tensor_value<float,1> mul(tensor_value<float,1>, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.sum.v1")]]
float sum(tensor_value<float,3>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.sum.v1")]]
float sum(tensor_value<float,1>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.dot.v1")]]
float dot(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
[[clang::annotate("matcore.experimental.mul.v1")]]
float mul(float, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.add.v1")]]
float add(float, float, Numerics) noexcept;
[[clang::annotate("matcore.experimental.publish.v1")]]
void publish(tensor_value<float,3>, tensor_view<float,3>) noexcept;
[[clang::annotate("matcore.experimental.publish.v1")]]
void publish(float, tensor_view<float,0>) noexcept;
[[clang::annotate("matcore.experimental.observe.v1")]]
void observe(tensor_view<float,3>) noexcept;
[[clang::annotate("matcore.experimental.observe.v1")]]
void observe(tensor_view<float,0>) noexcept;
[[clang::annotate("matcore.experimental.extent.v1")]]
Shape extent(tensor_value<float,3>, Shape) noexcept;
[[clang::annotate("matcore.experimental.extent.v1")]]
Shape extent(tensor_value<float,1>, Shape) noexcept;
[[clang::annotate("matcore.experimental.publish.v1")]]
void publish(Value, Storage) noexcept;
[[clang::annotate("matcore.experimental.publish.v1")]]
void publish(Value, tensor_view<float,2>) noexcept;
[[clang::annotate("matcore.experimental.publish.v1")]]
void publish(tensor_value<float,1>, tensor_view<float,1>) noexcept;
[[clang::annotate("matcore.experimental.observe.v1")]]
void observe(Storage) noexcept;
[[clang::annotate("matcore.experimental.observe.v1")]]
void observe(tensor_view<float,2>) noexcept;
[[clang::annotate("matcore.experimental.observe.v1")]]
void observe(tensor_view<float,1>) noexcept;
[[clang::annotate("matcore.experimental.rows.v1")]]
Shape rows(Value) noexcept;
[[clang::annotate("matcore.experimental.cols.v1")]]
Shape cols(Value) noexcept;
[[clang::annotate("matcore.experimental.complete.v1")]]
Result complete() noexcept;
#else
float read(tensor_view<float,0>) noexcept;
Value add(Value, Value, Numerics) noexcept;
Value add(Value, float, Numerics) noexcept;
Value mul(Value, Value, Numerics) noexcept;
Value mul(Value, float, Numerics) noexcept;
float sum(Value, Numerics) noexcept;
void observe(tensor_view<float,3>) noexcept;
void publish(tensor_value<float,3>, tensor_view<float,3>) noexcept;
float sum(tensor_value<float,3>, Numerics) noexcept;
tensor_value<float,3> add(tensor_value<float,3>, tensor_value<float,3>, Numerics) noexcept;
tensor_value<float,3> add(tensor_value<float,3>, float, Numerics) noexcept;
tensor_value<float,3> mul(tensor_value<float,3>, tensor_value<float,3>, Numerics) noexcept;
tensor_value<float,3> mul(tensor_value<float,3>, float, Numerics) noexcept;
Shape extent(tensor_value<float,3>, Shape) noexcept;
tensor_value<float,3> read(tensor_view<float,3>, Shape, Shape, Shape) noexcept;
tensor_value<float,1> add(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
tensor_value<float,1> add(tensor_value<float,1>, float, Numerics) noexcept;
tensor_value<float,1> mul(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
tensor_value<float,1> mul(tensor_value<float,1>, float, Numerics) noexcept;
float sum(tensor_value<float,1>, Numerics) noexcept;
float dot(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
float mul(float, float, Numerics) noexcept;
float add(float, float, Numerics) noexcept;
void publish(float, tensor_view<float,0>) noexcept;
void observe(tensor_view<float,0>) noexcept;
Value read(Storage, Shape, Shape) noexcept;
Value read(tensor_view<float,2>, Shape, Shape) noexcept;
tensor_value<float,1> read(tensor_view<float,1>, Shape) noexcept;
Value gemm(Value, Value, Numerics) noexcept;
tensor_value<float,1> gemv(Value, tensor_value<float,1>, Orientation, Numerics) noexcept;
Shape extent(tensor_value<float,1>, Shape) noexcept;
void publish(Value, Storage) noexcept;
void publish(Value, tensor_view<float,2>) noexcept;
void publish(tensor_value<float,1>, tensor_view<float,1>) noexcept;
void observe(Storage) noexcept;
void observe(tensor_view<float,2>) noexcept;
void observe(tensor_view<float,1>) noexcept;
Shape rows(Value) noexcept;
Shape cols(Value) noexcept;
Result complete() noexcept;
#endif
} // namespace matcore::mdsl

#endif
