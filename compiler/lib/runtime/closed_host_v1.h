#ifndef MATCORE_MDSLC_RUNTIME_CLOSED_HOST_V1_H
#define MATCORE_MDSLC_RUNTIME_CLOSED_HOST_V1_H

#include <matcore/region.h>
#include <cstddef>

namespace matcore::mdslc::runtime::closed_host_v1 {

// Private compile-trusted registry. No source/serialized identifier or callback
// creates a candidate. Default sessions retain the original strict native path;
// automatic explicitly chooses linked strict generated, otherwise strict native.
// Explicit values preserve the CPU-first private composition order. This is not
// a public or serialized candidate ABI; matched compiler/runtime artifacts remain
// required, and later private entries must not renumber these existing entries.
enum class Candidate : std::uint8_t {
  automatic = 0, native_strict = 1, generated_strict = 2, existing_native = 3,
  authenticated_openblas = 4, generated_reassociate = 5,
  generated_strict_avx = 6, generated_strict_avx2 = 7, generated_strict_avx512f = 8,
  generated_nvvm = 9, generated_rocdl = 10
};
enum class Implementation : std::uint8_t {
  none = 0, native_strict = 1, generated_strict = 2, existing_reference = 3,
  authenticated_openblas = 4, empty_output = 5, zero_reduction = 6, test_only = 7,
  generated_reassociate = 8, generated_strict_avx = 9, generated_strict_avx2 = 10,
  generated_strict_avx512f = 11, generated_nvvm = 12, generated_rocdl = 13,
  generated_strict_fused_pair = 14, generated_nvvm_fused_pair = 15,
  generated_rocdl_fused_pair = 16, generated_strict_gemv_normal = 17,
  generated_strict_gemv_transpose = 18, generated_strict_dot = 19,
  generated_strict_scalar_mul = 20, generated_strict_scalar_add = 21,
  vector_add_vv = 22, vector_add_vs = 23, vector_mul_vv = 24, vector_mul_vs = 25,
  vector_sum = 26, rank3_add = 27, rank3_sum = 28,
  matrix_add_vs = 29, matrix_mul_vv = 30, matrix_sum = 31,
  matrix_add_vv = 32, matrix_mul_vs = 33, rank3_add_vs = 34,
  rank3_mul_vv = 35, rank3_mul_vs = 36, generated_strict_tensor = 37,
  generated_host_libm_exp = 38, empty_maximum = 39,
  generated_strict_scalar_map = 40, generated_host_libm_scalar_exp = 41,
  generated_strict_scalar_iterate = 42, generated_strict_tensor_iterate = 43,
  zero_iterations = 44, generated_strict_contract_iterate = 45
};
enum class MatrixOrientation : std::uint8_t { Normal, Transpose };
struct Options { Candidate candidate = Candidate::native_strict; };
struct CandidateReport {
  Frontier frontier = 0;
  Candidate requested = Candidate::native_strict;
  Implementation actual = Implementation::none;
  Numeric numeric = Numeric::strict_f32;
  Code code = Code::ok;
  // A selected implementation may fail before producing a value. For a legacy
  // route, actual is set only after its own report confirms the fixed variant.
  bool invocation_attempted = false;
  bool value_issued = false;
  // Authentication probes are distinct from the requested GEMM: a first forced
  // provider request, including empty math, may run the fixed private probe.
  bool provider_contract_checked = false;
  bool provider_probe_invoked = false;
  std::uint32_t actual_threads = 0;
};
struct RankedValueStorageV1;
class ValueAbiV2;
using Value = ValueAbiV2;
// Immutable ownership handle only. No standard-library object layout or inline
// reference-count/destruction implementation crosses the helper/runtime seam.
class ValueAbiV2 {
public:
  ValueAbiV2() noexcept;
  ValueAbiV2(const Value &) noexcept;
  Value &operator=(const Value &) noexcept;
  ValueAbiV2(Value &&) noexcept;
  Value &operator=(Value &&) noexcept;
  ~ValueAbiV2() noexcept;
  bool valid() const noexcept;
  std::uint64_t rank() const noexcept;
  std::uint64_t extent(std::uint64_t axis) const noexcept;
  std::uint64_t rows() const noexcept;
  std::uint64_t columns() const noexcept;
  const float *data() const noexcept;
private:
  friend Session;
  RankedValueStorageV1 *storage_ = nullptr;
};

// Private, single-assignment compiler stack slot. The issuing Session and
// external payload must outlive every use; the compiler proves no intervening
// publication or escape. Extent arrays need only survive the read itself.
// This is not a Value: no ownership, external getters, publication or take.
class ReadLoanV1 {
public:
  ReadLoanV1() noexcept = default;
  ReadLoanV1(const ReadLoanV1 &) = delete;
  ReadLoanV1 &operator=(const ReadLoanV1 &) = delete;
private:
  friend Session;
  friend class TensorInputV1;
  const Session *issuer_ = nullptr;
  std::uint64_t publications_ = 0;
  std::uint64_t rank_ = 0;
  std::uint64_t dims_[8]{};
  std::size_t count_ = 0;
  const float *data_ = nullptr;
};

// Passed by value to synchronous fresh-destination general tensor shims.
// Only a null Value pointer denotes absence. A null loan is always invalid.
class TensorInputV1 {
public:
  constexpr TensorInputV1() noexcept = default;
  explicit constexpr TensorInputV1(const Value *v) noexcept : owned_(v) {}
  explicit constexpr TensorInputV1(const ReadLoanV1 *loan) noexcept
      : loan_(loan), borrowed_(true) {}
private:
  friend Session;
  union {
    const Value *owned_ = nullptr;
    const ReadLoanV1 *loan_;
  };
  bool borrowed_ = false;
  bool present() const noexcept { return borrowed_ || owned_; }
  const Value *owner() const noexcept { return borrowed_ ? nullptr : owned_; }
  bool valid(const Session *, std::uint64_t publications) const noexcept;
  std::uint64_t rank() const noexcept;
  std::uint64_t extent(std::uint64_t axis) const noexcept;
  const float *data() const noexcept;
};

// Private execution adapter, not a public source API or frozen ABI. This adapter
// does not authenticate source, accept serialized authority, or interpret an AST.
// These shapes are the internal synchronous leaf inputs/outputs and private
// test injection ABI. No production method accepts a candidate function.
// Production uses the closed registry above. GPU candidates explicitly stage
// private device buffers; these host pointers do not assert device residency.
namespace detail {
// Private helper/runtime layout revision, not semantic execution authority.
// Versioned class linkage prevents an old inline constructor COMDAT from
// hiding this reference. Neither gate nor ABI equivalence authenticates source.
// Bump the classes and symbol for incompatible Value/Session record changes.
extern "C" void matcore_closed_host_private_value_abi_v2() noexcept;
struct CandidateInput {
  const float *data;
  std::uint64_t rows;
  std::uint64_t columns;
};
struct CandidateOutput {
  float *data;
  std::uint64_t rows;
  std::uint64_t columns;
};
using TestCandidate = Code (*)(CandidateInput, CandidateInput, CandidateOutput,
                              void *context);
} // namespace detail

#if defined(MDSLC_CLOSED_HOST_TESTING)
struct TestHooks {
  // Fail this numbered attempted owned allocation, starting at one; zero off.
  std::uint64_t fail_allocation = 0;
  detail::TestCandidate candidate = nullptr;
  void *context = nullptr;
};
#endif

// Valid ordinary host float objects, declared capacity/lifetime/access and no
// concurrent conflicting access are caller preconditions, not pointer proofs.
// All external views MAY overlap. A normal read eagerly snapshots; the private
// derived forwarding route retains an already-published immutable value only
// after the compiler proves the same resource/version and this adapter repeats
// every required read guard. No pointer/descriptor inequality proves no-alias.
// A successful publish replaces its complete destination under normal-return
// semantics. All fallible preparation precedes its byte copy. This is neither
// concurrent atomicity nor crash recovery, and does not cover device/file export.
// Earlier publications survive later failure; failure is sticky and later calls
// perform no effects. Frontiers are positive and strictly increasing along the
// actual executed path, supplied by an authenticated generated wrapper.
// A Session is thread-confined. Reentry detection is not a lock or permission
// for concurrent calls, including calls that use disjoint external views.
// Allocation attempts/counts and instrumentation of replaceable allocation
// functions are realization details, not stable mathematical trace events.
// Returned allocation-failure frontiers and completed effect prefixes are kept.
// This bounded adapter trusts the linked runtime allocator/deallocator contract;
// it does not sandbox arbitrary interposed hooks that mutate host/FP state.
// In particular allocation, failure and deallocation must preserve caller FP
// state and introduce no arbitrary host effects. They can occur outside the
// numerical scope, including result destruction after a candidate returns.
class SessionAbiV2 {
public:
  SessionAbiV2() noexcept { detail::matcore_closed_host_private_value_abi_v2(); }
  explicit SessionAbiV2(Options options) noexcept : options_(options) {
    detail::matcore_closed_host_private_value_abi_v2();
  }
  ~SessionAbiV2() noexcept;
  SessionAbiV2(const Session &) = delete;
  Session &operator=(const Session &) = delete;
  SessionAbiV2(Session &&) = delete;
  Session &operator=(Session &&) = delete;

  Status read(Frontier, ResourceView, Value &) noexcept;
  Status read(Frontier, ResourceView, std::uint64_t requested_rows,
              std::uint64_t requested_columns, Value &) noexcept;
  Status readRanked(Frontier, RankedResourceView, std::uint64_t requested_rank,
                    const std::uint64_t *requested_extents, Value &) noexcept;
  // Same read predicates, no snapshot. Only for a compiler-derived loan
  // through the source general kit; all external resources still MAY alias.
  Status borrow(Frontier, ResourceView, std::uint64_t requested_rows,
                std::uint64_t requested_columns, ReadLoanV1 &) noexcept;
  Status borrowRanked(Frontier, RankedResourceView, std::uint64_t requested_rank,
                      const std::uint64_t *requested_extents, ReadLoanV1 &) noexcept;
  // Snapshot a rank-zero tensor into a private scalar SSA slot at this read
  // frontier. No ownership allocation or arithmetic; failure leaves it intact.
  Status readScalar(Frontier, RankedResourceView, float &) noexcept;
  // Compiler-derived same-resource/current-version reuse. This method alone
  // grants no source authority or alias proof. Validate the original read in
  // its original order before retaining the value; never hide a snapshot fallback.
  Status readForwarded(Frontier, ResourceView, std::uint64_t requested_rows,
                       std::uint64_t requested_columns, const Value &published,
                       Value &) noexcept;
  Status gemm(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  // Only the dedicated source kit binds these two strong rank-(2,1,1)
  // leaves. An ordinary generated-strict GEMM is not a GEMV implementation.
  Status gemv(Frontier, const Value &matrix, const Value &vector,
              MatrixOrientation, Numeric, Value &) noexcept;
  // The bool-convertible status, not an f32 bit pattern, carries success.
  // On failure the caller's scalar out-slot retains its preceding value.
  Status dot(Frontier, const Value &, const Value &, Numeric, float &) noexcept;
  Status scalarMul(Frontier, float, float, Numeric, float &) noexcept;
  Status scalarAdd(Frontier, float, float, Numeric, float &) noexcept;
  Status elementwiseAdd(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  Status elementwiseAdd(Frontier, const Value &, float, Numeric, Value &) noexcept;
  Status elementwiseMul(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  Status elementwiseMul(Frontier, const Value &, float, Numeric, Value &) noexcept;
  Status sum(Frontier, const Value &, Numeric, float &) noexcept;
  Status addRank3(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  Status addRank3(Frontier, const Value &, float, Numeric, Value &) noexcept;
  Status mulRank3(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  Status mulRank3(Frontier, const Value &, float, Numeric, Value &) noexcept;
  Status sumRank3(Frontier, const Value &, Numeric, float &) noexcept;
  Status matrixAdd(Frontier, const Value &, float, Numeric, Value &) noexcept;
  Status matrixAdd(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  Status matrixMul(Frontier, const Value &, const Value &, Numeric, Value &) noexcept;
  Status matrixMul(Frontier, const Value &, float, Numeric, Value &) noexcept;
  Status matrixSum(Frontier, const Value &, Numeric, float &) noexcept;
  // General source slot, SSA scalars only. Unary maps ignore y. No tensor
  // descriptor, storage handle or output publication crosses this frontier.
  Status strictScalarMap(Frontier, std::uint64_t spec, float x, float y, float &out) noexcept;
  // A verified, total recurrence owns one frontier. The session receives
  // scalar operands, never a source callback, body bytecode or mutable state.
  Status strictIterate(Frontier, float initial, float invariant, std::uint64_t steps,
                       float &out) noexcept;
  // Pointwise lift over an owned dense value. A distinct result slot retains
  // the seed for zero trips or an empty domain, otherwise receives fresh
  // storage. Neither case consumes the seed or exposes a partial result.
  Status strictIterateTensor(Frontier, std::uint64_t spec, const Value &initial,
                             float invariant, std::uint64_t count, Value &out) noexcept;
  // A live read loan may feed the synchronous lift, never the result slot.
  // Even a bypass must materialize an owned result for a borrowed seed.
  Status strictIterateTensorInput(Frontier, std::uint64_t spec, TensorInputV1 initial,
                                  float invariant, std::uint64_t count, Value &out) noexcept;
  // Owned, same-shape invariant at each coordinate. Both inputs may be
  // the same immutable value, but neither may be the output slot.
  Status strictIterateTensorField(Frontier, std::uint64_t spec, const Value &initial,
                                  const Value &invariant, std::uint64_t count, Value &out) noexcept;
  // Coupled backedge. Both inputs are immutable owners, possibly the
  // same value. The square matrix must preserve the selected state edge
  // even at zero trips. Neither input slot can be the result slot.
  // Only the sliced right-edge signature shortens multi-trip scratch;
  // the result always retains the entire state shape.
  Status strictIterateContract(Frontier, std::uint64_t spec, const Value &initial,
                               const Value &matrix, std::uint64_t count, Value &out) noexcept;
  // Guard-only broadcast for an authenticated adjacent, sole RHS use. The
  // compiler keeps both operands live and binds that same like as the next
  // map's lhs. No Value, allocation, candidate invocation or borrowed pointer.
  Status checkBroadcast(Frontier, std::uint64_t spec, const Value &small,
                        const Value &like) noexcept;
  // A bridged sum's broadcast still checks an owned small input. The
  // shape witness for the virtual full-sized result may be a loan.
  Status checkBroadcastInputs(Frontier, std::uint64_t spec, TensorInputV1 small,
                              TensorInputV1 like) noexcept;
  // Guard-only dense tensor/tensor map. A checked broadcast or preceding
  // self-map may supply its shape through x twice. The compiler keeps the
  // original operands live for the terminal leaf. No value or pending state.
  Status checkMap(Frontier, std::uint64_t spec, const Value &x,
                  const Value &y) noexcept;
  // Guard-only dense tensor/scalar map. The compiler binds the scalar SSA
  // operand at the terminal leaf; no rank-zero tensor or arithmetic here.
  Status checkScalarRhsMap(Frontier, std::uint64_t spec, const Value &x) noexcept;
  Status checkScalarRhsMapInput(Frontier, std::uint64_t spec, TensorInputV1 x) noexcept;
  Status checkMapInputs(Frontier, std::uint64_t spec, TensorInputV1 x,
                        TensorInputV1 y) noexcept;
  // Source-issued strict f32 tensor operations and the separately authorized
  // host-libm f32 exp. The signature fixes the operation, profile, ranks and
  // axes or predicate; dynamic extents come from validated inputs.
  // SelectCmp requires both auxiliary arms with the same shape as x and y.
  // A bridged mapped sum takes just aux0, an owned broadcast operand. Its
  // full inputs x and y may independently borrow. All other ops omit both.
  // A projected map rechecks the small y against x and writes fresh storage
  // through an output handle distinct from both inputs. It cannot consume x.
  // A mapped sum or map pair rechecks equal shapes (or every aligned
  // dimension of the smaller y for projected fusion) before removing any
  // reduction axis. Any tensor destination must be distinct from both inputs.
  // Exactly one out-slot is required (scalar only for a full reduction).
  Status strictTensor(Frontier, std::uint64_t spec, const Value &x,
                      const Value *y, float scalar_rhs, Value *out,
                      float *scalar_out, const Value *aux0 = nullptr,
                      const Value *aux1 = nullptr) noexcept;
  Status strictTensorInputs(Frontier, std::uint64_t spec, TensorInputV1 x,
                            TensorInputV1 y, float scalar_rhs, Value *out,
                            float *scalar_out, TensorInputV1 aux0 = {},
                            TensorInputV1 aux1 = {}) noexcept;
  // Only for a compiler-proved last use of x by a pointwise binary map.
  // No outstanding borrows or subsequent reads of x are permitted; runtime
  // additionally requires sole ownership and a distinct empty result slot.
  // y may name x itself. Rejection before transfer leaves x intact. Once
  // consumed, x stays invalid even if the leaf fails after a partial write.
  Status consumeTensor(Frontier, std::uint64_t spec, Value &x,
                       const Value *y, float scalar_rhs, Value &out) noexcept;
  // Compiler-derived adjacent C=A*B; E=C*D only, with private single-use C.
  // This entry grants no source authority. f2 must be f1+1 without wrap. It
  // retains full original f1 checks/FP scope before f2 checks and allocations;
  // no C Value is issued. Explicit generated_strict/generated_nvvm/generated_rocdl
  // + strict/strict require their separately issued combined realization, never
  // a callback. GPU shared implementation failure belongs to f2, not a fictitious
  // producer launch; actual f1 guards/discovery remain fallible at f1. Unknown
  // device completion quarantines owned resources and poisons the GPU adapter.
  // Leaf invocation additionally requires nonempty E and N>0, exact dense
  // descriptors and runtime-owned disjoint E/workspace[min(4,M),N]. K may be
  // zero: producer +0 must still multiply D (including Inf/NaN) in the consumer.
  // The trusted optimized object may use conforming memset for bounded private
  // zero fills: no recoverable failure/arbitrary host effects or FP-control
  // changes. That CPU leaf property is not ascribed to fallible GPU workers.
  // Arbitrary libc interposition is excluded, like allocator hooks.
  Status gemmStrictFusedPair(Frontier f1, Frontier f2, const Value &a,
                            const Value &b, const Value &d, Numeric first,
                            Numeric second, Value &result) noexcept;
  Status publish(Frontier, const Value &, ResourceView) noexcept;
  Status publishRanked(Frontier, const Value &, RankedResourceView) noexcept;
  Status publishScalar(Frontier, float, RankedResourceView) noexcept;
  // Observation captures immutable contents at this frontier. It is not an
  // arbitrary host callback, an external export, or merely a counter increment.
  Status observe(Frontier, ResourceView) noexcept;
  Status observeRanked(Frontier, RankedResourceView) noexcept;
  Status complete(Frontier) noexcept;
  Status status() const noexcept { return status_; }
  // Snapshot of the last attempted candidate, not mutable registry authority.
  // Reads, publications, observations and sticky skips do not rewrite it.
  CandidateReport candidateReport() const noexcept { return candidate_report_; }
  // Returns a stable immutable handle, not a pointer invalidated by record growth.
  Value observation(std::uint64_t index) const noexcept;
  Frontier observationFrontier(std::uint64_t index) const noexcept;
  // Generated wrappers retire a completed/failed invocation exactly once.
  // Moving already-owned observation records cannot allocate or fail after
  // publication. Diagnostic strings have compiler-owned static lifetime.
  matcore::mdsl::Result takeResult(
      matcore::mdsl::SourceLocation failure = {}) && noexcept;

#if defined(MDSLC_CLOSED_HOST_TESTING)
  // Only exported by the separately compiled test variant, never production.
  // Configure before the first operation. Misuse fails at diagnostic frontier
  // zero (there is no source operation for test-harness configuration).
  void configureForTesting(TestHooks) noexcept;
  std::uint64_t allocationAttemptsForTesting() const noexcept;
#endif

private:
  struct ActiveCall;
  Status invokeStrictScalar(Frontier, std::uint64_t spec, float x, float y,
                            const std::uint64_t *steps, float &out) noexcept;
  enum class IterationBody { Pointwise, Contract };
  Status invokeTensorIteration(IterationBody, Frontier, std::uint64_t spec, TensorInputV1 initial,
                               float scalar, const Value *field, std::uint64_t count,
                               Value &out) noexcept;
  struct TensorShape;
  Status issueLoan(Frontier, const float *, std::size_t count, std::uint64_t rank,
                   const std::uint64_t *dims, ReadLoanV1 &) noexcept;
  enum class ProducerGuard { Broadcast, Map, ScalarRhsMap };
  Status checkTensorProducer(Frontier, std::uint64_t spec, TensorInputV1,
                             TensorInputV1, ProducerGuard) noexcept;
  template<Implementation P>
  Status checkedScalar(Frontier, Numeric, float &, float, float, const Value *, const Value *) noexcept;
  template<Implementation P, class Right>
  Status checkedMap(Frontier, const Value &, Right, Numeric, Value &) noexcept;
  bool begin(Frontier) noexcept;
  Status fail(Code, Frontier) noexcept;
  Status succeed(Frontier) noexcept;
  bool allocationAllowed() noexcept;
  Code snapshot(ResourceView, Value &) noexcept;
  Code snapshotRanked(RankedResourceView, Value &) noexcept;
  Code allocateRanked(std::uint64_t rank, const std::uint64_t *extents,
                      std::size_t count, Value &) noexcept;
  Status appendObservation(Frontier, Value &&) noexcept;
  Code allocate(std::uint64_t rows, std::uint64_t columns,
                Value &) noexcept;
  Status status_;
  Options options_;
  CandidateReport candidate_report_;
  bool active_ = false;
  bool result_taken_ = false;
  Frontier active_frontier_ = 0;
  ObservationBlock *observations_ = nullptr;
  // Fixed layout across the production/test declarations; production has no
  // setter and compiles out every callback/injection use.
  [[maybe_unused]] std::uint64_t allocation_attempts_ = 0;
  [[maybe_unused]] std::uint64_t fail_allocation_ = 0;
  [[maybe_unused]] detail::TestCandidate test_candidate_ = nullptr;
  [[maybe_unused]] void *test_context_ = nullptr;
};

const char *message(Code) noexcept;
const char *implementationName(Implementation) noexcept;

} // namespace matcore::mdslc::runtime::closed_host_v1
#endif
