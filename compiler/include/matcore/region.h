#ifndef MATCORE_EXPERIMENTAL_REGION_H
#define MATCORE_EXPERIMENTAL_REGION_H

// Experimental C++-hosted mathematical regions. Source and ABI may evolve.
// An MDSLC-compiled function returns a checked result; ordinary C++ callers
// need no compiler internals. The intrinsics below have no runtime fallback.
#include <matcore/detail/region_storage.h>
#include <type_traits>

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
using Access = ::matcore::mdslc::runtime::closed_host_v1::Access;
using Error = ::matcore::mdslc::runtime::closed_host_v1::Code;
enum class Numerics { strict_f32, reassociate_f32, host_libm_f32 };
enum class Orientation { normal, transpose };
enum class Predicate { less, less_equal, equal, not_equal, greater, greater_equal };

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
struct Value {
  static constexpr unsigned rank = 2;
  Value() = delete;
};

// Explicit dense host view and immutable, source-only mathematical value.
// Naming a specialization alone does not qualify its rank or element type.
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
template<class T, unsigned Rank> struct tensor_value {
  static constexpr unsigned rank = Rank;
  tensor_value() = delete;
};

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
  Observation(::matcore::mdslc::runtime::closed_host_v1::ObservationBlock *, Shape) noexcept;
  ::matcore::mdslc::runtime::closed_host_v1::ObservationBlock *block_ = nullptr;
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
    return ::matcore::mdslc::runtime::closed_host_v1::message(status_.code);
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
  friend ::matcore::mdslc::runtime::closed_host_v1::Session;
  Result(::matcore::mdslc::runtime::closed_host_v1::Status status,
         ::matcore::mdslc::runtime::closed_host_v1::ObservationBlock *observations,
         SourceLocation failure) noexcept
      : status_(status), observations_(observations), failure_(failure) {}
  ::matcore::mdslc::runtime::closed_host_v1::Status status_;
  ::matcore::mdslc::runtime::closed_host_v1::ObservationBlock *observations_ = nullptr;
  SourceLocation failure_;
};

// A rank-two result is always the original matrix Value. This spelling
// only selects a C++ return type; admission rechecks the canonical Sema type
// and the independent Program shape law before a value can be issued.
namespace detail {
template<unsigned Rank>
using dense_result = ::std::conditional_t<Rank == 2, Value, tensor_value<float, Rank>>;
template<class T>
concept DenseValue = T::rank > 0 && T::rank <= 8 && ::std::is_same_v<T, dense_result<T::rank>>;
} // namespace detail

// Snapshot one external f32 object at this checked read frontier. The scalar
// result preserves the object's bits and does not alias the view.
#if defined(__clang__)
[[clang::annotate("matcore.experimental.read.v1")]]
#endif
float read(tensor_view<float,0>) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.read.v1")]]
#endif
Value read(Storage, Shape, Shape) noexcept;
// The rank is static; extents remain explicit and checked at this read site.
template<unsigned Rank, class... Dims>
  requires (Rank > 0 && Rank <= 8 && sizeof...(Dims) == Rank)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.read.v1")]]
#endif
detail::dense_result<Rank> read(tensor_view<float,Rank>, Dims...) noexcept;

#if defined(__clang__)
[[clang::annotate("matcore.experimental.gemm.v1")]]
#endif
Value gemm(Value, Value, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.gemv.v1")]]
#endif
tensor_value<float,1> gemv(Value, tensor_value<float,1>, Orientation, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.dot.v1")]]
#endif
float dot(tensor_value<float,1>, tensor_value<float,1>, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.mul.v1")]]
#endif
float mul(float, float, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.add.v1")]]
#endif
float add(float, float, Numerics) noexcept;
// The named step is source syntax for an isolated strict f32 recurrence.
// It is never invoked as C++; initial and invariant are immutable SSA values.
// Count: literal or Shape parameter in [0, INT64_MAX]. Zero forwards initial.
#if defined(__clang__)
[[clang::annotate("matcore.experimental.iterate.v1")]]
#endif
float iterate(Shape count, float initial, float (&step)(float, float) noexcept,
              float invariant) noexcept;
// Independent state per element. The invariant is one shared scalar or the
// value at that same coordinate of an immutable, equally shaped tensor.
// Preserve every axis. No neighbour reads or intermediate publications.
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.iterate.v1")]]
#endif
X iterate(Shape count, X initial, float (&step)(float, float) noexcept,
          float invariant) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.iterate.v1")]]
#endif
X iterate(Shape count, X initial, float (&step)(float, float) noexcept,
          X invariant) noexcept;
// Whole-state recurrence. With the matrix on the left, contract the first
// state axis; with it on the right, contract the last. Each trip consumes
// the complete previous value and preserves every extent.
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.iterate.v1")]]
#endif
X iterate(Shape count, X initial, X (&step)(X, Value) noexcept,
          Value invariant) noexcept;
// Scalar SSA stays f32. Subtraction, division and square root require
// strict_f32; exp alone requires the explicit host_libm_f32 permission.
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sub.v1")]]
#endif
float sub(float, float, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.div.v1")]]
#endif
float div(float, float, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sqrt.v1")]]
#endif
float sqrt(float, Numerics) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.exp.v1")]]
#endif
float exp(float, Numerics) noexcept;

// Dense maps preserve every logical axis. Two tensor operands require
// equal extents on every axis. Only an f32 RHS can be implicitly projected.
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.add.v1")]]
#endif
X add(X, X, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.add.v1")]]
#endif
X add(X, float, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.mul.v1")]]
#endif
X mul(X, X, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.mul.v1")]]
#endif
X mul(X, float, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sub.v1")]]
#endif
X sub(X, X, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sub.v1")]]
#endif
X sub(X, float, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.div.v1")]]
#endif
X div(X, X, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.div.v1")]]
#endif
X div(X, float, Numerics) noexcept;
// Eager, pointwise selection on four equal-shape tensors with strict_f32.
// Only not_equal is true for unordered comparisons. The chosen f32 bits
// are preserved, including NaN payloads and the sign of zero.
template<Predicate P, detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.select_cmp.v1")]]
#endif
X select_cmp(X lhs, X rhs, X on_true, X on_false, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sqrt.v1")]]
#endif
X sqrt(X, Numerics) noexcept;
// Only host_libm_f32: host expf, with the caller's errno and FP state restored.
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.exp.v1")]]
#endif
X exp(X, Numerics) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sum.v1")]]
#endif
float sum(X, Numerics) noexcept;
template<unsigned Axis, detail::DenseValue X>
  requires (X::rank > 1 && Axis < X::rank)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.sum_axis.v1")]]
#endif
detail::dense_result<X::rank - 1> sum_axis(X, Numerics) noexcept;
// Ordered maximumf: propagate NaNs, prefer +0 to -0, start at -infinity.
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.max.v1")]]
#endif
float max(X, Numerics) noexcept;
template<unsigned Axis, detail::DenseValue X>
  requires (X::rank > 1 && Axis < X::rank)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.max_axis.v1")]]
#endif
detail::dense_result<X::rank - 1> max_axis(X, Numerics) noexcept;

// Match X to the contiguous axes of the higher-rank Y starting at Axis.
// Y contributes its immutable shape, not its element values.
template<unsigned Axis, detail::DenseValue X, detail::DenseValue Y>
  requires (X::rank < Y::rank && Axis <= Y::rank - X::rank)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.broadcast.v1")]]
#endif
Y broadcast(X, Y, Numerics) noexcept;
// Structural operations require strict_f32 and preserve each element's bits.
// Exchange two distinct axes of X, including the corresponding extents.
template<unsigned I, unsigned J, detail::DenseValue X>
  requires (I != J && I < X::rank && J < X::rank)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.swap_axes.v1")]]
#endif
X swap_axes(X, Numerics) noexcept;
// Preserve X's flat row-major sequence. Y supplies only its shape; both
// element counts must agree, including two empty tensors of different ranks.
template<detail::DenseValue X, detail::DenseValue Y>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.reshape_like.v1")]]
#endif
Y reshape_like(X, Y, Numerics) noexcept;
// Drop the two matching axes. Keep all other X axes followed by Y axes.
template<unsigned A, unsigned B, detail::DenseValue X, detail::DenseValue Y>
  requires (A < X::rank && B < Y::rank && X::rank + Y::rank > 2 && X::rank + Y::rank - 2 <= 8)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.contract.v1")]]
#endif
detail::dense_result<X::rank + Y::rank - 2> contract(X, Y, Numerics) noexcept;

#if defined(__clang__)
[[clang::annotate("matcore.experimental.publish.v1")]]
#endif
void publish(float, tensor_view<float,0>) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.publish.v1")]]
#endif
void publish(Value, Storage) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.publish.v1")]]
#endif
void publish(X, tensor_view<float,X::rank>) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.observe.v1")]]
#endif
void observe(Storage) noexcept;
template<unsigned Rank> requires (Rank <= 8)
#if defined(__clang__)
[[clang::annotate("matcore.experimental.observe.v1")]]
#endif
void observe(tensor_view<float,Rank>) noexcept;
template<detail::DenseValue X>
#if defined(__clang__)
[[clang::annotate("matcore.experimental.extent.v1")]]
#endif
Shape extent(X, Shape) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.rows.v1")]]
#endif
Shape rows(Value) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.cols.v1")]]
#endif
Shape cols(Value) noexcept;
#if defined(__clang__)
[[clang::annotate("matcore.experimental.complete.v1")]]
#endif
Result complete() noexcept;
} // namespace matcore::mdsl

#endif
