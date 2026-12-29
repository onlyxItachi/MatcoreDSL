#include "closed_host_v1.h"
#include "StrictTensorSpec.h"
#include "closed_gpu_capability_v1.h"
#include "../platform/closed_fp_environment_v1.h"
#include "../platform/closed_cpu_isa_v1.h"

#include <cfenv>
#include <algorithm>
#include <cerrno>
#include <array>
#include <bit>
#include <cmath>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <new>
#include <mutex>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(MDSLC_CLOSED_HOST_LEGACY_CANDIDATES)
#include "matcore/runtime_c.h"
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_REASSOCIATE)
#include "closed_generated_capability_v1.h"
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_NVVM)
#include "closed_cuda_candidate_v1.h"
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_ROCDL)
#include "closed_rocdl_candidate_v1.h"
#endif

#if defined(__FAST_MATH__)
#error "closed host strict-f32 adapter must not be compiled with fast math"
#endif

#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF
#endif

namespace matcore::mdslc::runtime::closed_host_v1 {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24);

struct RankedValueStorageV1 {
  std::atomic<std::uint64_t> references{1};
  std::uint64_t rows = 0;
  std::uint64_t columns = 0;
  std::vector<float> elements;
  // Keep the common first two extents inline. Legacy matrices and vectors
  // incur no separate allocation for shape; higher ranks own their suffix.
  std::uint64_t rank = 2;
  std::unique_ptr<std::uint64_t[]> more_extents;
};

static void retain(RankedValueStorageV1 *storage) noexcept {
  if (storage && storage->references.fetch_add(1, std::memory_order_relaxed) ==
                     std::numeric_limits<std::uint64_t>::max())
    std::terminate();
}
static void release(RankedValueStorageV1 *storage) noexcept {
  if (storage && storage->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
    delete storage;
}
namespace detail {
extern "C" void matcore_closed_host_private_value_abi_v2() noexcept {}
}

ValueAbiV2::ValueAbiV2() noexcept = default;
ValueAbiV2::ValueAbiV2(const Value &other) noexcept : storage_(other.storage_) { retain(storage_); }
Value &ValueAbiV2::operator=(const Value &other) noexcept {
  if (this != &other) {
    retain(other.storage_);
    release(storage_);
    storage_ = other.storage_;
  }
  return *this;
}
ValueAbiV2::ValueAbiV2(Value &&other) noexcept : storage_(std::exchange(other.storage_, nullptr)) {}
Value &ValueAbiV2::operator=(Value &&other) noexcept {
  if (this != &other) {
    release(storage_);
    storage_ = std::exchange(other.storage_, nullptr);
  }
  return *this;
}
ValueAbiV2::~ValueAbiV2() noexcept { release(storage_); }

// Allocated lazily before the first observation effect; mutable only while the
// producing Session is thread-confined. After retirement it is immutable, and
// independent owning public handles may be transferred between host threads.
// This record is runtime-only and versioned: old helper vector COMDATs must not
// supply constructors/destructors for the smaller opaque-Value element layout.
struct ObservationAbiV2 { Frontier frontier; Value value; };
struct ObservationBlock {
  std::atomic<std::uint64_t> references{1};
  std::vector<ObservationAbiV2> values;
};
static void retain(ObservationBlock *block) noexcept {
  if (block && block->references.fetch_add(1, std::memory_order_relaxed) ==
                   std::numeric_limits<std::uint64_t>::max())
    std::terminate();
}
static void release(ObservationBlock *block) noexcept {
  if (block && block->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
    delete block;
}
SessionAbiV2::~SessionAbiV2() noexcept { release(observations_); }

namespace {
#if defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
// One strong source-issued entry, never a caller-supplied dispatch table.
extern "C" std::uint32_t __matcore_strict_tensor_v2(
    std::uint64_t frontier, std::uint64_t spec, const float *x, const float *y,
    float *out, const std::uint64_t *x_dims, const std::uint64_t *y_dims,
    float scalar_rhs, const TensorExtraV2 *extra) noexcept;
#endif
#if defined(MDSLC_CLOSED_HOST_SOURCE_DENSE) && !defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX)
#error "The dense bundle must also bind the matrix family"
#endif
#if defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX) && !defined(MDSLC_CLOSED_HOST_SOURCE_RANK3)
#error "The matrix bundle must also bind the rank-three family"
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT) || \
    defined(MDSLC_CLOSED_HOST_GENERATED_REASSOCIATE) || \
    defined(MDSLC_CLOSED_HOST_GENERATED_STRICT_ISA) || \
    defined(MDSLC_CLOSED_HOST_SOURCE_GEMV) || defined(MDSLC_CLOSED_HOST_SOURCE_SCALAR) || \
    defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR) || \
    defined(MDSLC_HAS_FUSED_PAIR_CPU_V1)
// Private pinned MLIR 21 Linux LP64 identity-memref ABI, never an installed type.
struct GeneratedMemref {
  float *allocated;
  float *aligned;
  std::int64_t offset;
  std::int64_t sizes[2];
  std::int64_t strides[2];
};
static_assert(sizeof(GeneratedMemref) == 56 && alignof(GeneratedMemref) == 8);
static_assert(offsetof(GeneratedMemref, sizes) == 24 &&
              offsetof(GeneratedMemref, strides) == 40);
#if defined(MDSLC_CLOSED_HOST_SOURCE_GEMV) || defined(MDSLC_CLOSED_HOST_SOURCE_SCALAR) || defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR)
struct GeneratedVectorMemref {
  float *allocated;
  float *aligned;
  std::int64_t offset;
  std::int64_t sizes[1];
  std::int64_t strides[1];
};
static_assert(sizeof(GeneratedVectorMemref) == 40 && alignof(GeneratedVectorMemref) == 8 &&
              offsetof(GeneratedVectorMemref, sizes) == 24 &&
              offsetof(GeneratedVectorMemref, strides) == 32);
#if defined(MDSLC_CLOSED_HOST_SOURCE_SCALAR)
extern "C" float _mlir_ciface___matcore_strict_dot_f32_v1(GeneratedVectorMemref *, GeneratedVectorMemref *);
extern "C" float __matcore_strict_scalar_mul_f32_v1(float, float);
extern "C" float __matcore_strict_scalar_add_f32_v1(float, float);
#endif
#if defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR)
#if !defined(MDSLC_CLOSED_HOST_SOURCE_SCALAR)
#error "The vector bundle must also bind its scalar leaves"
#endif
extern "C" void _mlir_ciface___matcore_strict_vector_add_vv_f32_v1(GeneratedVectorMemref *, GeneratedVectorMemref *, GeneratedVectorMemref *);
extern "C" void _mlir_ciface___matcore_strict_vector_add_vs_f32_v1(GeneratedVectorMemref *, float, GeneratedVectorMemref *);
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vv_f32_v1(GeneratedVectorMemref *, GeneratedVectorMemref *, GeneratedVectorMemref *);
extern "C" void _mlir_ciface___matcore_strict_vector_mul_vs_f32_v1(GeneratedVectorMemref *, float, GeneratedVectorMemref *);
extern "C" float _mlir_ciface___matcore_strict_vector_sum_f32_v1(GeneratedVectorMemref *);
#endif
#if defined(MDSLC_CLOSED_HOST_SOURCE_GEMV)
extern "C" void _mlir_ciface___matcore_strict_gemv_normal_f32_v1(
    GeneratedMemref *, GeneratedVectorMemref *, GeneratedVectorMemref *);
extern "C" void _mlir_ciface___matcore_strict_gemv_transpose_f32_v1(
    GeneratedMemref *, GeneratedVectorMemref *, GeneratedVectorMemref *);
#endif
#if defined(MDSLC_CLOSED_HOST_SOURCE_RANK3)
#if !defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR)
#error "The rank-three bundle must also bind the vector family"
#endif
template<unsigned Rank> struct RankedLeafMemref {
  float *allocated, *aligned;
  std::int64_t offset, sizes[Rank], strides[Rank];
};
using M3 = RankedLeafMemref<3>;
static_assert(sizeof(M3)==72 && alignof(M3)==8 && offsetof(M3,sizes)==24 && offsetof(M3,strides)==48);
extern "C" void _mlir_ciface___matcore_strict_rank3_add_f32_v1(M3 *,M3 *,M3 *);
extern "C" float _mlir_ciface___matcore_strict_rank3_sum_f32_v1(M3 *);
#if defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX)
extern "C" void _mlir_ciface___matcore_strict_matrix_add_vs_f32_v1(GeneratedMemref *,float,GeneratedMemref *);
extern "C" void _mlir_ciface___matcore_strict_matrix_mul_vv_f32_v1(GeneratedMemref *,GeneratedMemref *,GeneratedMemref *);
extern "C" float _mlir_ciface___matcore_strict_matrix_sum_f32_v1(GeneratedMemref *);
#endif
#if defined(MDSLC_CLOSED_HOST_SOURCE_DENSE)
extern "C" void _mlir_ciface___matcore_strict_matrix_add_vv_f32_v1(GeneratedMemref *,GeneratedMemref *,GeneratedMemref *);
extern "C" void _mlir_ciface___matcore_strict_matrix_mul_vs_f32_v1(GeneratedMemref *,float,GeneratedMemref *);
extern "C" void _mlir_ciface___matcore_strict_rank3_add_vs_f32_v1(M3 *,float,M3 *);
extern "C" void _mlir_ciface___matcore_strict_rank3_mul_vv_f32_v1(M3 *,M3 *,M3 *);
extern "C" void _mlir_ciface___matcore_strict_rank3_mul_vs_f32_v1(M3 *,float,M3 *);
#endif
// Called only for immutable, validated, nonempty storage; every suffix
// product is bounded by the full checked count. Huge empty shapes bypass it.
template<unsigned Rank>
RankedLeafMemref<Rank> nonemptyDescriptor(const Value &v,float *data) noexcept {
  RankedLeafMemref<Rank> m{data,data,0,{},{}};
  std::int64_t stride=1;
  for (unsigned axis=Rank; axis--;) {
    m.sizes[axis]=static_cast<std::int64_t>(v.extent(axis));
    m.strides[axis]=stride;
    stride*=m.sizes[axis];
  }
  return m;
}
#endif
GeneratedVectorMemref vectorDescriptor(RankedValueStorageV1 &s) noexcept {
  auto *data = s.elements.data();
  return {data, data, 0, {static_cast<std::int64_t>(s.rows)}, {1}};
}
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT)
extern "C" void _mlir_ciface___matcore_strict_gemm_f32_v1(
    GeneratedMemref *, GeneratedMemref *, GeneratedMemref *);
#endif
#if defined(MDSLC_HAS_FUSED_PAIR_CPU_V1)
extern "C" void _mlir_ciface___matcore_strict_fused_gemm_f32_v1(
    GeneratedMemref *, GeneratedMemref *, GeneratedMemref *, GeneratedMemref *,
    GeneratedMemref *);
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT_ISA)
extern "C" void _mlir_ciface___matcore_strict_gemm_f32_avx_v1(
    GeneratedMemref *, GeneratedMemref *, GeneratedMemref *);
extern "C" void _mlir_ciface___matcore_strict_gemm_f32_avx2_v1(
    GeneratedMemref *, GeneratedMemref *, GeneratedMemref *);
extern "C" void _mlir_ciface___matcore_strict_gemm_f32_avx512f_v1(
    GeneratedMemref *, GeneratedMemref *, GeneratedMemref *);
#endif
#if defined(MDSLC_CLOSED_HOST_GENERATED_REASSOCIATE)
extern "C" void _mlir_ciface___matcore_reassociate_gemm_f32_avx2_v1(
    GeneratedMemref *, GeneratedMemref *, GeneratedMemref *);
#endif
[[maybe_unused]] GeneratedMemref descriptor(const RankedValueStorageV1 &value) noexcept {
  auto *data = const_cast<float *>(value.elements.data());
  return {data, data, 0,
          {static_cast<std::int64_t>(value.rows),
           static_cast<std::int64_t>(value.columns)},
          {static_cast<std::int64_t>(value.columns), 1}};
}
#endif

Candidate selectedCandidate(Candidate request) noexcept {
  if (request != Candidate::automatic) return request;
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT)
  return Candidate::generated_strict;
#else
  return Candidate::native_strict;
#endif
}

Code candidateLegality(Candidate request, Numeric numeric) noexcept {
  switch (selectedCandidate(request)) {
  case Candidate::native_strict: return Code::ok;
  case Candidate::generated_nvvm:
#if defined(MDSLC_CLOSED_HOST_GENERATED_NVVM)
    return detail::cudaCandidateAvailable();
#else
    return Code::candidate_unavailable;
#endif
  case Candidate::generated_rocdl:
#if defined(MDSLC_CLOSED_HOST_GENERATED_ROCDL)
    return detail::rocdlCandidateAvailable();
#else
    return Code::candidate_unavailable;
#endif
  case Candidate::generated_strict:
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT)
    return Code::ok;
#else
    return Code::candidate_unavailable;
#endif
  case Candidate::generated_reassociate:
    if (numeric != Numeric::reassociate_f32)
      return Code::candidate_incompatible;
#if defined(MDSLC_CLOSED_HOST_GENERATED_REASSOCIATE)
    {
      // Direct discovery can query OS state through syscalls. Preserve errno;
      // do not run discovery for unchosen or numerically incompatible routes.
      // No legacy packed-kernel selftest or implementation claim is inherited.
      const int saved_errno = errno;
      const auto capabilities = platform::discover_cpu_capabilities_v2({});
      errno = saved_errno;
      return detail::generatedReassociateCpuSupported(capabilities)
                 ? Code::ok : Code::candidate_unavailable;
    }
#else
    return Code::candidate_unavailable;
#endif
  case Candidate::generated_strict_avx:
  case Candidate::generated_strict_avx2:
  case Candidate::generated_strict_avx512f:
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT_ISA)
    {
      const auto isa = request == Candidate::generated_strict_avx
          ? platform::StrictCpuIsaV1::AVX
          : request == Candidate::generated_strict_avx2
              ? platform::StrictCpuIsaV1::AVX2 : platform::StrictCpuIsaV1::AVX512F;
      return platform::closedCpuIsaSupportedV1(isa, platform::discoverClosedCpuIsaFactsV1())
          ? Code::ok : Code::candidate_unavailable;
    }
#else
    return Code::candidate_unavailable;
#endif
  case Candidate::existing_native:
  case Candidate::authenticated_openblas:
    if (numeric != Numeric::reassociate_f32)
      return Code::candidate_incompatible;
#if !defined(MDSLC_CLOSED_HOST_LEGACY_CANDIDATES)
    return Code::candidate_unavailable;
#else
    if (request == Candidate::authenticated_openblas) {
#if !defined(MDSLC_CLOSED_HOST_OPENBLAS)
      return Code::candidate_unavailable;
#endif
    }
    return Code::ok;
#endif
  case Candidate::automatic: break;
  }
  return Code::invalid_candidate;
}

#if defined(MDSLC_CLOSED_HOST_LEGACY_CANDIDATES)
matcore_tensor_desc_v0 legacyDescriptor(const float *data, std::uint64_t rows,
                                      std::uint64_t columns,
                                      bool writable) noexcept {
  matcore_tensor_desc_v0 descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.data = const_cast<float *>(data);
  descriptor.dtype = MATCORE_DTYPE_F32_V0;
  descriptor.rank = 2;
  descriptor.dims[0] = static_cast<std::int64_t>(rows);
  descriptor.dims[1] = static_cast<std::int64_t>(columns);
  descriptor.strides[0] = descriptor.dims[1];
  descriptor.strides[1] = 1;
  descriptor.memory_space = MATCORE_MEMORY_SPACE_HOST_V0;
  descriptor.mutability = writable ? MATCORE_MUTABILITY_READ_WRITE_V0
                                   : MATCORE_MUTABILITY_READ_ONLY_V0;
  return descriptor;
}

Code legacyGemm(Candidate candidate, const float *lhs, const float *rhs,
                float *output, std::uint64_t m, std::uint64_t n,
                std::uint64_t k, CandidateReport &evidence) noexcept {
  auto a = legacyDescriptor(lhs, m, k, false);
  auto b = legacyDescriptor(rhs, k, n, false);
  auto c = legacyDescriptor(output, m, n, true);
  matcore_policy_v0 policy{};
  policy.struct_size = sizeof(policy);
  policy.target = MATCORE_TARGET_CPU_V0;
  policy.fallback = MATCORE_FALLBACK_ERROR_V0;
  matcore_cpu_gemm_execution_options_v1 options{};
  options.abi_version = MATCORE_RUNTIME_EXECUTION_ABI_VERSION_V1;
  options.struct_size = sizeof(options);
  options.requested_threads = 1;
  const bool provider = candidate == Candidate::authenticated_openblas;
  options.request = provider ? MATCORE_CPU_GEMM_REQUEST_FORCE_EXTERNAL_OPENBLAS_V2
                            : MATCORE_CPU_GEMM_REQUEST_FORCE_REFERENCE_V2;
  matcore_cpu_gemm_plan_report_v2 report{};
  report.abi_version = MATCORE_RUNTIME_PLAN_ABI_VERSION_V2;
  report.struct_size = sizeof(report);
  evidence.invocation_attempted = true;
  const auto status = matcore_runtime_gemm_f32_execute_v1(
      &c, &a, &b, &policy, &options, nullptr, 0, &report);
  const char *expected = provider ? "cpu.external.openblas.f32.v1"
                                  : "cpu.reference.f32.v1";
  const bool identified = report.selected_stable_id != nullptr &&
                         std::strcmp(report.selected_stable_id, expected) == 0 &&
                         report.selected_actual_threads == 1 &&
                         report.selected_workspace_bytes == 0;
  if (identified) {
    evidence.actual = provider ? Implementation::authenticated_openblas
                              : Implementation::existing_reference;
    evidence.actual_threads = 1;
  }
  if (status.code == MATCORE_STATUS_UNAVAILABLE_VARIANT_V0)
    return Code::candidate_unavailable;
  if (status.code != MATCORE_STATUS_OK_V0 || !identified ||
      report.plan_status != MATCORE_CPU_PLAN_STATUS_SELECTED_V1)
    return Code::candidate_failure;
  return Code::ok;
}

bool sameNumber(float a, float b) noexcept {
  return (std::isnan(a) && std::isnan(b)) ||
         std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

bool allowedPair(float result, float a, float b, float c, float d) noexcept {
  const float p = a * b, q = c * d, z = 0.0F;
  const float zp = z + p, zq = z + q, pq = p + q;
  // This bounded probe checks membership, not agreement with one arbitrary
  // reassociated oracle. NaN payloads are deliberately outside the contract.
  for (float value : std::array<float, 9>{zp + q, zq + p, z + pq,
           std::fma(a, b, zq), std::fma(c, d, zp),
           std::fma(a, b, std::fma(c, d, z)),
           std::fma(c, d, std::fma(a, b, z)),
           z + std::fma(a, b, q), z + std::fma(c, d, p)})
    if (sameNumber(result, value)) return true;
  return false;
}

Code closedProviderContract(CandidateReport &evidence) noexcept {
  static std::once_flag once;
  static Code result = Code::candidate_incompatible;
  evidence.provider_contract_checked = true;
  try {
    // Runs inside the full FP scope. Stack-only Matcore fixture preparation;
    // the unchanged runtime authenticates provider identity and thread/FP state.
    // This does not prove all versions/cores or substitute for release evidence.
    std::call_once(once, [&] {
      evidence.provider_probe_invoked = true;
      const float tiny = std::numeric_limits<float>::denorm_min();
      const float inf = std::numeric_limits<float>::infinity();
      const std::array<float, 8> a{-1, 0x1.000002p0F, tiny, 0, inf, -inf, -0.0F, -0.0F};
      const std::array<float, 8> b{1, 1, 0, -1, 0x1.fffffep-1F, 1, 1, -1};
      std::array<float, 16> out{};
      CandidateReport probe;
      auto code = legacyGemm(Candidate::authenticated_openblas, a.data(), b.data(),
                             out.data(), 4, 4, 2, probe);
      if (code != Code::ok) { result = code; return; }
      for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j)
          if (!allowedPair(out[4*i+j], a[2*i], b[j], a[2*i+1], b[4+j]))
            return;
      for (const auto pair : std::array<std::array<float, 2>, 4>{
             std::array<float, 2>{-0.0F, 1.0F}, {tiny, 0.5F}, {inf, 0.0F}, {tiny, 1.0F}}) {
        float scalar = 99;
        code = legacyGemm(Candidate::authenticated_openblas, &pair[0], &pair[1],
                          &scalar, 1, 1, 1, probe);
        if (code != Code::ok) { result = code; return; }
        const float product = pair[0] * pair[1], separate = 0.0F + product;
        if (!sameNumber(scalar, separate) &&
            !sameNumber(scalar, std::fma(pair[0], pair[1], 0.0F))) return;
      }
      result = Code::ok;
    });
  } catch (...) {
    return Code::candidate_failure;
  }
  return result;
}
#endif

constexpr bool supportedPlatform() noexcept {
  return platform::closedFpPlatformSupportedV1();
}

Code extent(std::uint64_t rows, std::uint64_t columns,
            std::size_t &elements) noexcept {
  constexpr auto maximum = static_cast<std::uint64_t>(
      std::numeric_limits<std::int64_t>::max());
  if (rows > maximum || columns > maximum ||
      (rows != 0 && columns > maximum / rows))
    return Code::extent_overflow;
  const auto count = rows * columns;
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
      count > static_cast<std::uint64_t>(
                  std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float))
    return Code::extent_overflow;
  elements = static_cast<std::size_t>(count);
  return Code::ok;
}

Code validateRange(float *data, std::uint64_t capacity, Access access,
                   bool write, std::size_t elements) noexcept {
  if (capacity < elements) return Code::insufficient_capacity;
  if (write && access != Access::read_write) return Code::access_denied;
  if (elements == 0) return Code::ok;
  const auto address = reinterpret_cast<std::uintptr_t>(data);
  if (data == nullptr || address % alignof(float) != 0)
    return Code::invalid_view;
  if (elements * sizeof(float) >
      std::numeric_limits<std::uintptr_t>::max() - address)
    return Code::extent_overflow;
  return Code::ok;
}
Code validate(ResourceView view, bool write, std::size_t &elements) noexcept {
  if (view.access != Access::read_only && view.access != Access::read_write)
    return Code::invalid_view;
  const auto code = extent(view.rows, view.columns, elements);
  return code != Code::ok ? code :
      validateRange(view.data, view.capacity_elements, view.access, write, elements);
}

Code extentArray(std::uint64_t rank, const std::uint64_t *dims) noexcept {
  if (rank == 0) return Code::ok;
  if (rank > std::uint64_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(*dims))
    return Code::extent_overflow;
  const auto address = reinterpret_cast<std::uintptr_t>(dims);
  if (!dims || address % alignof(std::uint64_t) != 0) return Code::invalid_view;
  return rank * sizeof(*dims) <= std::numeric_limits<std::uintptr_t>::max() - address ?
      Code::ok : Code::extent_overflow;
}
Code rankedExtent(std::uint64_t rank, const std::uint64_t *dims,
                  std::size_t &elements) noexcept {
  const auto code = extentArray(rank, dims);
  if (code != Code::ok) return code;
  // Inspect every extent even when another is zero. But a trailing zero
  // legitimately makes the extent product zero, without huge allocations.
  bool empty = false;
  for (std::uint64_t i = 0; i < rank; ++i) {
    if (dims[i] > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
      return Code::extent_overflow;
    if (dims[i] == 0) empty = true;
  }
  elements = empty ? 0 : 1;
  if (empty) return Code::ok;
  constexpr auto max_elements = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
  for (std::uint64_t i = 0; i < rank; ++i) {
    if (dims[i] > max_elements / elements) return Code::extent_overflow;
    elements *= static_cast<std::size_t>(dims[i]);
  }
  return Code::ok;
}
Code validate(RankedResourceView v, bool write, std::size_t &elements) noexcept {
  if (v.dtype != DType::F32 || (v.access != Access::read_only && v.access != Access::read_write))
    return Code::invalid_view;
  const auto code = rankedExtent(v.rank, v.extents, elements);
  return code != Code::ok ? code : validateRange(v.data, v.capacity_elements, v.access, write, elements);
}

// Requested shape always precedes descriptor validation, for both snapshots
// and loans. Do not inspect extents behind a mismatched descriptor rank.
Code requestedShape(ResourceView view, std::uint64_t rows, std::uint64_t columns) noexcept {
  std::size_t count = 0;
  const auto code = extent(rows, columns, count);
  if (code != Code::ok) return code;
  return view.rows == rows && view.columns == columns ? Code::ok : Code::shape_mismatch;
}
Code requestedShape(RankedResourceView view, std::uint64_t rank,
                    const std::uint64_t *dims) noexcept {
  std::size_t count = 0;
  auto code = rankedExtent(rank, dims, count);
  if (code != Code::ok) return code;
  if (view.rank != rank) return Code::shape_mismatch;
  code = extentArray(rank, view.extents);
  if (code != Code::ok) return code;
  for (std::uint64_t i = 0; i < rank; ++i)
    if (dims[i] != view.extents[i]) return Code::shape_mismatch;
  return Code::ok;
}

// Full thread controls AND sticky status; distinct from the old runtime's
// intentionally control-only helper. Restoration failure cannot return normally.
using ScopedFp = platform::ClosedFpEnvironmentV1;

void strictGemm(const RankedValueStorageV1 &lhs, const RankedValueStorageV1 &rhs,
                RankedValueStorageV1 &result) noexcept {
  if (result.elements.empty()) return;
  for (std::uint64_t i = 0; i < lhs.rows; ++i) {
    for (std::uint64_t j = 0; j < rhs.columns; ++j) {
      float sum = 0.0F;
      for (std::uint64_t k = 0; k < lhs.columns; ++k) {
        const float product = lhs.elements[i * lhs.columns + k] *
                              rhs.elements[k * rhs.columns + j];
        sum = sum + product;
      }
      result.elements[i * rhs.columns + j] = sum;
    }
  }
}
} // namespace

bool ValueAbiV2::valid() const noexcept { return static_cast<bool>(storage_); }
std::uint64_t ValueAbiV2::rank() const noexcept { return storage_ ? storage_->rank : 0; }
std::uint64_t ValueAbiV2::extent(std::uint64_t axis) const noexcept {
  if (axis >= rank()) return 0;
  if (axis == 0) return storage_->rows;
  if (axis == 1) return storage_->columns;
  return storage_->more_extents[axis - 2];
}
std::uint64_t ValueAbiV2::rows() const noexcept { return rank() == 2 ? storage_->rows : 0; }
std::uint64_t ValueAbiV2::columns() const noexcept {
  return rank() == 2 ? storage_->columns : 0;
}
const float *ValueAbiV2::data() const noexcept {
  return storage_ ? storage_->elements.data() : nullptr;
}

struct SessionAbiV2::ActiveCall {
  explicit ActiveCall(Session &session) noexcept : session(session) {}
  ~ActiveCall() { session.active_ = false; session.active_frontier_ = 0; }
  Session &session;
};

Status SessionAbiV2::fail(Code code, Frontier frontier) noexcept {
  if (status_.code == Code::ok) {
    status_.code = code;
    status_.failed_frontier = frontier;
  }
  return status_;
}
Status SessionAbiV2::succeed(Frontier frontier) noexcept {
  if (status_) status_.completed_frontier = frontier;
  return status_;
}
bool SessionAbiV2::begin(Frontier frontier) noexcept {
  if (result_taken_) { fail(Code::already_complete, frontier); return false; }
  if (!status_) return false;
  if (active_) { fail(Code::reentrant_use, active_frontier_); return false; }
  if (status_.completed) { fail(Code::already_complete, frontier); return false; }
  if (frontier == 0 || frontier <= status_.completed_frontier) {
    fail(Code::invalid_frontier, frontier);
    return false;
  }
  if (!supportedPlatform()) {
    fail(Code::unsupported_fp_environment, frontier);
    return false;
  }
  active_ = true;
  active_frontier_ = frontier;
  return true;
}
bool SessionAbiV2::allocationAllowed() noexcept {
#if defined(MDSLC_CLOSED_HOST_TESTING)
  ++allocation_attempts_;
  return fail_allocation_ == 0 || allocation_attempts_ != fail_allocation_;
#else
  return true;
#endif
}
Code SessionAbiV2::allocate(std::uint64_t rows, std::uint64_t columns,
                       Value &storage) noexcept {
  std::size_t count = 0;
  const auto code = extent(rows, columns, count);
  if (code != Code::ok) return code;
  const std::uint64_t dims[2] = {rows, columns};
  return allocateRanked(2, dims, count, storage);
}
Code SessionAbiV2::allocateRanked(std::uint64_t rank, const std::uint64_t *dims,
                                 std::size_t count, Value &storage) noexcept {
  // Private only: callers established count and representability first.
  try {
    if (!allocationAllowed()) return Code::allocation_failure;
    auto fresh = std::make_unique<RankedValueStorageV1>();
    fresh->rank = rank;
    fresh->rows = rank > 0 ? dims[0] : 0;
    fresh->columns = rank > 1 ? dims[1] : 0;
    if (rank > 2) {
      if (!allocationAllowed()) return Code::allocation_failure;
      fresh->more_extents = std::make_unique<std::uint64_t[]>(rank - 2);
      std::copy_n(dims + 2, rank - 2, fresh->more_extents.get());
    }
    if (count != 0) {
      if (!allocationAllowed()) return Code::allocation_failure;
      fresh->elements.resize(count);
    }
    release(storage.storage_);
    storage.storage_ = fresh.release();
    return Code::ok;
  } catch (...) {
    return Code::allocation_failure;
  }
}
Code SessionAbiV2::snapshot(ResourceView view,
                       Value &storage) noexcept {
  std::size_t count = 0;
  auto code = validate(view, false, count);
  if (code != Code::ok) return code;
  code = allocate(view.rows, view.columns, storage);
  if (code != Code::ok) return code;
  if (count != 0)
    std::memcpy(storage.storage_->elements.data(), view.data, count * sizeof(float));
  return Code::ok;
}

Status SessionAbiV2::read(Frontier frontier, ResourceView view, Value &result) noexcept {
  return read(frontier, view, view.rows, view.columns, result);
}
Code SessionAbiV2::snapshotRanked(RankedResourceView view, Value &storage) noexcept {
  std::size_t count = 0;
  auto code = validate(view, false, count);
  if (code != Code::ok) return code;
  code = allocateRanked(view.rank, view.extents, count, storage);
  if (code != Code::ok) return code;
  if (count) std::memcpy(storage.storage_->elements.data(), view.data, count * sizeof(float));
  return Code::ok;
}
Status SessionAbiV2::readRanked(Frontier frontier, RankedResourceView view,
                                std::uint64_t rank, const std::uint64_t *dims,
                                Value &result) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  auto code = requestedShape(view, rank, dims);
  if (code != Code::ok) return fail(code, frontier);
  Value value;
  code = snapshotRanked(view, value);
  if (code != Code::ok) return fail(code, frontier);
  result = std::move(value);
  return succeed(frontier);
}
Status SessionAbiV2::readScalar(Frontier frontier, RankedResourceView view,
                               float &result) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  // As in readRanked, check the requested shape before the view. Rank zero
  // has no axes to compare, but still requires one readable f32 object.
  if (view.rank != 0) return fail(Code::shape_mismatch, frontier);
  std::size_t count = 0;
  const auto code = validate(view, false, count);
  if (code != Code::ok) return fail(code, frontier);
  std::memmove(&result, view.data, sizeof(float));
  return succeed(frontier);
}
Status SessionAbiV2::read(Frontier frontier, ResourceView view,
                     std::uint64_t rows, std::uint64_t columns,
                     Value &result) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  const auto requested = requestedShape(view, rows, columns);
  if (requested != Code::ok) return fail(requested, frontier);
  Value storage;
  const auto code = snapshot(view, storage);
  if (code != Code::ok) return fail(code, frontier);
  result = std::move(storage);
  return succeed(frontier);
}
Status SessionAbiV2::borrow(Frontier f, ResourceView view, std::uint64_t rows,
                            std::uint64_t columns, ReadLoanV1 &result) noexcept {
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  auto code = requestedShape(view, rows, columns);
  if (code != Code::ok) return fail(code, f);
  std::size_t count = 0;
  code = validate(view, false, count);
  if (code != Code::ok) return fail(code, f);
  const std::uint64_t dims[] = {rows, columns};
  return issueLoan(f, view.data, count, 2, dims, result);
}
Status SessionAbiV2::borrowRanked(Frontier f, RankedResourceView view,
                                  std::uint64_t rank, const std::uint64_t *dims,
                                  ReadLoanV1 &result) noexcept {
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  if (!rank || rank > maxTensorRank) return fail(Code::invalid_value, f);
  auto code = requestedShape(view, rank, dims);
  if (code != Code::ok) return fail(code, f);
  std::size_t count = 0;
  code = validate(view, false, count);
  if (code != Code::ok) return fail(code, f);
  return issueLoan(f, view.data, count, rank, dims, result);
}
Status SessionAbiV2::issueLoan(Frontier f, const float *data, std::size_t count,
                               std::uint64_t rank, const std::uint64_t *dims,
                               ReadLoanV1 &result) noexcept {
  static_assert(std::extent_v<decltype(result.dims_)> == maxTensorRank);
  if (result.issuer_) return fail(Code::invalid_value, f);
  if (options_.candidate != Candidate::generated_strict)
    return fail(Code::candidate_incompatible, f);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  (void)data; (void)count; (void)rank; (void)dims;
  return fail(Code::candidate_unavailable, f);
#else
  result.issuer_ = this;
  result.publications_ = status_.publications;
  result.rank_ = rank;
  std::copy_n(dims, rank, result.dims_);
  result.count_ = count;
  result.data_ = data;
  return succeed(f);
#endif
}
Status SessionAbiV2::readForwarded(Frontier frontier, ResourceView view,
                                std::uint64_t rows, std::uint64_t columns,
                                const Value &published, Value &result) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  std::size_t count = 0;
  const auto requested = requestedShape(view, rows, columns);
  if (requested != Code::ok) return fail(requested, frontier);
  const auto code = validate(view, false, count);
  if (code != Code::ok) return fail(code, frontier);
  // These are compiler-realization sanity checks, not substitutes for the
  // source read predicates above. Copying the ownership handle cannot allocate
  // or inspect host resource bytes. The original result survives every failure.
  if (!published.valid()) return fail(Code::invalid_value, frontier);
  if (published.rank() != 2 || published.rows() != rows || published.columns() != columns)
    return fail(Code::shape_mismatch, frontier);
  result = published;
  return succeed(frontier);
}
Status SessionAbiV2::gemm(Frontier frontier, const Value &lhs, const Value &rhs,
                     Numeric numeric, Value &result) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {frontier, options_.candidate, Implementation::none, numeric};
  const auto rejected = [&](Code code) noexcept {
    candidate_report_.code = code;
    return fail(code, frontier);
  };
  if (!lhs.valid() || !rhs.valid()) return rejected(Code::invalid_value);
  if (numeric != Numeric::strict_f32 && numeric != Numeric::reassociate_f32)
    return rejected(Code::invalid_value);
  if (lhs.rank() != 2 || rhs.rank() != 2 || lhs.columns() != rhs.rows())
    return rejected(Code::shape_mismatch);
  auto code = candidateLegality(options_.candidate, numeric);
  if (code == Code::ok &&
      (options_.candidate == Candidate::generated_nvvm ||
       options_.candidate == Candidate::generated_rocdl)) {
    std::size_t elements = 0;
    code = extent(lhs.rows(), rhs.columns(), elements);
    if (code == Code::ok &&
        !detail::closedGpuShapeCompatibleV1(lhs.rows(), rhs.columns(), lhs.columns()))
      code = Code::candidate_incompatible;
  }
  if (code != Code::ok) return rejected(code);
  Value owned_storage;
  code = allocate(lhs.rows(), rhs.columns(), owned_storage);
  if (code != Code::ok) return rejected(code);
  auto *storage = owned_storage.storage_;
  ScopedFp environment;
  if (!environment.valid()) return rejected(Code::unsupported_fp_environment);
#if defined(MDSLC_CLOSED_HOST_LEGACY_CANDIDATES)
  if (options_.candidate == Candidate::authenticated_openblas) {
    code = closedProviderContract(candidate_report_);
    if (!environment.controlsUnchanged()) code = Code::candidate_failure;
    if (code != Code::ok) {
      environment.restore();
      return rejected(code);
    }
  }
#endif
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_ != nullptr) {
    candidate_report_.actual = Implementation::test_only;
    candidate_report_.invocation_attempted = true;
    try {
      code = test_candidate_(
          {lhs.storage_->elements.data(), lhs.rows(), lhs.columns()},
          {rhs.storage_->elements.data(), rhs.rows(), rhs.columns()},
          {storage->elements.data(), storage->rows, storage->columns},
          test_context_);
    } catch (...) {
      code = Code::candidate_failure;
    }
  } else
#endif
  {
    // Availability and numerical compatibility remain forced-choice obligations
    // even for empty math. Never enter generated zero-output outer loops or the
    // old runtime's positive-shape-only/BLAS quick-return contract for empties.
    if (storage->elements.empty()) {
      candidate_report_.actual = Implementation::empty_output;
    } else if (lhs.columns() == 0) {
      // vector<float> value initialization already produced positive zero.
      candidate_report_.actual = Implementation::zero_reduction;
    } else {
      switch (selectedCandidate(options_.candidate)) {
      case Candidate::native_strict:
        candidate_report_.actual = Implementation::native_strict;
        candidate_report_.invocation_attempted = true;
        candidate_report_.actual_threads = 1;
        strictGemm(*lhs.storage_, *rhs.storage_, *storage);
        break;
      case Candidate::generated_strict:
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT)
        {
          auto a = descriptor(*lhs.storage_), b = descriptor(*rhs.storage_);
          auto c = descriptor(*storage);
          candidate_report_.actual = Implementation::generated_strict;
          candidate_report_.invocation_attempted = true;
          candidate_report_.actual_threads = 1;
          _mlir_ciface___matcore_strict_gemm_f32_v1(&a, &b, &c);
        }
#else
        code = Code::candidate_unavailable;
#endif
        break;
      case Candidate::generated_reassociate:
#if defined(MDSLC_CLOSED_HOST_GENERATED_REASSOCIATE)
        {
          auto a = descriptor(*lhs.storage_), b = descriptor(*rhs.storage_);
          auto c = descriptor(*storage);
          candidate_report_.actual = Implementation::generated_reassociate;
          candidate_report_.invocation_attempted = true;
          candidate_report_.actual_threads = 1;
          _mlir_ciface___matcore_reassociate_gemm_f32_avx2_v1(&a, &b, &c);
        }
#else
        code = Code::candidate_unavailable;
#endif
        break;
      case Candidate::generated_nvvm:
#if defined(MDSLC_CLOSED_HOST_GENERATED_NVVM)
        candidate_report_.actual = Implementation::generated_nvvm;
        candidate_report_.invocation_attempted = true;
        code = detail::cudaGemmCandidate(
            {lhs.data(), lhs.rows(), lhs.columns()},
            {rhs.data(), rhs.rows(), rhs.columns()},
            {storage->elements.data(), storage->rows, storage->columns});
#else
        code = Code::candidate_unavailable;
#endif
        break;
      case Candidate::generated_rocdl:
#if defined(MDSLC_CLOSED_HOST_GENERATED_ROCDL)
        candidate_report_.actual = Implementation::generated_rocdl;
        candidate_report_.invocation_attempted = true;
        code = detail::rocdlGemmCandidate(
            {lhs.data(), lhs.rows(), lhs.columns()},
            {rhs.data(), rhs.rows(), rhs.columns()},
            {storage->elements.data(), storage->rows, storage->columns});
#else
        code = Code::candidate_unavailable;
#endif
        break;
      case Candidate::generated_strict_avx:
      case Candidate::generated_strict_avx2:
      case Candidate::generated_strict_avx512f:
#if defined(MDSLC_CLOSED_HOST_GENERATED_STRICT_ISA)
        {
          auto a = descriptor(*lhs.storage_), b = descriptor(*rhs.storage_);
          auto c = descriptor(*storage);
          candidate_report_.invocation_attempted = true;
          candidate_report_.actual_threads = 1;
          switch (options_.candidate) {
          case Candidate::generated_strict_avx:
            candidate_report_.actual = Implementation::generated_strict_avx;
            _mlir_ciface___matcore_strict_gemm_f32_avx_v1(&a, &b, &c);
            break;
          case Candidate::generated_strict_avx2:
            candidate_report_.actual = Implementation::generated_strict_avx2;
            _mlir_ciface___matcore_strict_gemm_f32_avx2_v1(&a, &b, &c);
            break;
          case Candidate::generated_strict_avx512f:
            candidate_report_.actual = Implementation::generated_strict_avx512f;
            _mlir_ciface___matcore_strict_gemm_f32_avx512f_v1(&a, &b, &c);
            break;
          default: code = Code::invalid_candidate; break;
          }
        }
#else
        code = Code::candidate_unavailable;
#endif
        break;
      case Candidate::existing_native:
      case Candidate::authenticated_openblas:
#if defined(MDSLC_CLOSED_HOST_LEGACY_CANDIDATES)
        code = legacyGemm(options_.candidate, lhs.storage_->elements.data(),
                          rhs.storage_->elements.data(), storage->elements.data(),
                          lhs.rows(), rhs.columns(), lhs.columns(), candidate_report_);
#else
        code = Code::candidate_unavailable;
#endif
        break;
      case Candidate::automatic: code = Code::invalid_candidate; break;
      }
    }
  }
  if (!environment.controlsUnchanged()) code = Code::candidate_failure;
  environment.restore();
  // Test-hook reentry may already have failed this Session. Never issue a value
  // or clear that error merely because the outer candidate returned success.
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (code != Code::ok) return rejected(code);
  result = std::move(owned_storage);
  candidate_report_.value_issued = true;
  return succeed(frontier);
}
Status SessionAbiV2::gemv(Frontier frontier, const Value &matrix, const Value &vector,
                           MatrixOrientation orientation, Numeric numeric, Value &result) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {frontier, options_.candidate, Implementation::none, numeric};
  const auto rejected = [&](Code code) noexcept {
    candidate_report_.code = code;
    return fail(code, frontier);
  };
  if (!matrix.valid() || !vector.valid()) return rejected(Code::invalid_value);
  if ((orientation != MatrixOrientation::Normal && orientation != MatrixOrientation::Transpose) ||
      (numeric != Numeric::strict_f32 && numeric != Numeric::reassociate_f32))
    return rejected(Code::invalid_value);
  if (matrix.rank() != 2 || vector.rank() != 1) return rejected(Code::shape_mismatch);
  const bool transpose = orientation == MatrixOrientation::Transpose;
  const auto reduction = matrix.extent(transpose ? 0 : 1);
  if (reduction != vector.extent(0)) return rejected(Code::shape_mismatch);
  if (options_.candidate != Candidate::generated_strict || numeric != Numeric::strict_f32)
    return rejected(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return rejected(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GEMV)
  // Even empty outputs require the requested implementation to be available.
  (void)result;
  return rejected(Code::candidate_unavailable);
#else
  const auto length = matrix.extent(transpose ? 1 : 0);
  std::size_t count = 0;
  auto code = rankedExtent(1, &length, count);
  if (code != Code::ok) return rejected(code);
  Value output;
  code = allocateRanked(1, &length, count, output);
  if (code != Code::ok) return rejected(code);
  ScopedFp environment;
  if (!environment.valid()) return rejected(Code::unsupported_fp_environment);
  if (length == 0) {
    candidate_report_.actual = Implementation::empty_output;
  } else if (reduction == 0) {
    // Positive zero from value-initialization, without entering a leaf.
    candidate_report_.actual = Implementation::zero_reduction;
  } else {
    auto a = descriptor(*matrix.storage_);
    auto x = vectorDescriptor(*vector.storage_);
    auto y = vectorDescriptor(*output.storage_);
    candidate_report_.invocation_attempted = true;
    candidate_report_.actual_threads = 1;
    if (transpose) {
      candidate_report_.actual = Implementation::generated_strict_gemv_transpose;
      _mlir_ciface___matcore_strict_gemv_transpose_f32_v1(&a, &x, &y);
    } else {
      candidate_report_.actual = Implementation::generated_strict_gemv_normal;
      _mlir_ciface___matcore_strict_gemv_normal_f32_v1(&a, &x, &y);
    }
  }
  if (!environment.controlsUnchanged()) code = Code::candidate_failure;
  environment.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (code != Code::ok) return rejected(code);
  result = std::move(output);
  candidate_report_.value_issued = true;
  return succeed(frontier);
#endif
}
// Compile-time specialization keeps each checked method connected to exactly
// its strong symbol. There is no submitted function, run-time opcode or heap
// scalar handle. The only external write is the last, after full FP restore.
template<Implementation P>
Status SessionAbiV2::checkedScalar(Frontier f, Numeric numeric, float &out,
    float a, float b, const Value *x, const Value *w) noexcept {
  constexpr unsigned rank=P==Implementation::rank3_sum ? 3 : P==Implementation::matrix_sum ? 2 : 1;
  constexpr bool dot = P == Implementation::generated_strict_dot, sum = P == Implementation::vector_sum || rank>1;
  static_assert(dot || sum || P == Implementation::generated_strict_scalar_mul ||
                P == Implementation::generated_strict_scalar_add);
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f, options_.candidate, Implementation::none, numeric};
  auto reject = [&](Code c) { candidate_report_.code = c; return fail(c, f); };
  if constexpr (dot || sum) {
    if (!x->valid() || (dot && !w->valid())) return reject(Code::invalid_value);
    if (x->rank() != rank || (dot && (w->rank() != 1 || x->extent(0) != w->extent(0)))) return reject(Code::shape_mismatch);
  }
  if (numeric != Numeric::strict_f32 && numeric != Numeric::reassociate_f32) return reject(Code::invalid_value);
  if (options_.candidate != Candidate::generated_strict || numeric != Numeric::strict_f32)
    return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_SCALAR)
  (void)a; (void)b; (void)out;
  return reject(Code::candidate_unavailable);
#else
#if !defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR)
  if constexpr (sum) return reject(Code::candidate_unavailable);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_RANK3)
  if constexpr (rank==3) return reject(Code::candidate_unavailable);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX)
  if constexpr (rank==2) return reject(Code::candidate_unavailable);
#endif
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);
  float value;
  candidate_report_.actual = P;
  if constexpr (dot || sum) {
    if (x->storage_->elements.empty()) {
      candidate_report_.actual = Implementation::zero_reduction;
      value = 0.0F;
    } else {
      candidate_report_.invocation_attempted = true;
      if constexpr (rank==3) {
#if defined(MDSLC_CLOSED_HOST_SOURCE_RANK3)
        auto lhs=nonemptyDescriptor<3>(*x,x->storage_->elements.data());
        value=_mlir_ciface___matcore_strict_rank3_sum_f32_v1(&lhs);
#else
        return reject(Code::candidate_unavailable);
#endif
      } else if constexpr (rank==2) {
#if defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX)
        auto lhs=descriptor(*x->storage_);
        value=_mlir_ciface___matcore_strict_matrix_sum_f32_v1(&lhs);
#else
        return reject(Code::candidate_unavailable);
#endif
      } else if constexpr (dot) {
        auto lhs=vectorDescriptor(*x->storage_), rhs=vectorDescriptor(*w->storage_);
        value = _mlir_ciface___matcore_strict_dot_f32_v1(&lhs, &rhs);
      }
#if defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR)
      else { auto lhs=vectorDescriptor(*x->storage_); value=_mlir_ciface___matcore_strict_vector_sum_f32_v1(&lhs); }
#else
      else return reject(Code::candidate_unavailable);
#endif
    }
  } else {
    candidate_report_.invocation_attempted = true;
    if constexpr (P == Implementation::generated_strict_scalar_mul)
      value = __matcore_strict_scalar_mul_f32_v1(a, b);
    else value = __matcore_strict_scalar_add_f32_v1(a, b);
  }
  if (candidate_report_.invocation_attempted) candidate_report_.actual_threads = 1;
  const bool unchanged = fp.controlsUnchanged();
  fp.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (!unchanged) return reject(Code::candidate_failure);
  out = value;
  candidate_report_.value_issued = true;
  return succeed(f);
#endif
}
Status SessionAbiV2::dot(Frontier f, const Value &x, const Value &w, Numeric n, float &out) noexcept {
  return checkedScalar<Implementation::generated_strict_dot>(f,n,out,0,0,&x,&w);
}
Status SessionAbiV2::sum(Frontier f, const Value &x, Numeric n, float &out) noexcept {
  return checkedScalar<Implementation::vector_sum>(f,n,out,0,0,&x,nullptr);
}
Status SessionAbiV2::sumRank3(Frontier f,const Value &x,Numeric n,float &out) noexcept {
  return checkedScalar<Implementation::rank3_sum>(f,n,out,0,0,&x,nullptr);
}
Status SessionAbiV2::matrixSum(Frontier f,const Value &x,Numeric n,float &out) noexcept {
  return checkedScalar<Implementation::matrix_sum>(f,n,out,0,0,&x,nullptr);
}
// A borrowed pointer is usable only within this synchronous invocation and
// before *any* publication, including an empty or scalar one. Every successful
// publish increments publications, bounded by strictly increasing frontiers.
bool TensorInputV1::valid(const Session *session, std::uint64_t publications) const noexcept {
  if (!borrowed_) return owned_ && owned_->valid();
  return loan_ && loan_->issuer_ == session && loan_->publications_ == publications &&
         loan_->rank_ && loan_->rank_ <= maxTensorRank && (!loan_->count_ || loan_->data_);
}
std::uint64_t TensorInputV1::rank() const noexcept {
  return borrowed_ ? loan_->rank_ : owned_->rank();
}
std::uint64_t TensorInputV1::extent(std::uint64_t axis) const noexcept {
  return borrowed_ ? loan_->dims_[axis] : owned_->extent(axis);
}
const float *TensorInputV1::data() const noexcept {
  return borrowed_ ? loan_->data_ : owned_->data();
}

struct SessionAbiV2::TensorShape {
  std::array<std::uint64_t, maxTensorRank> lhs{}, rhs{}, output{};
  std::uint64_t rank = 0;
  Code bind(const TensorSignature &, TensorInputV1 x, TensorInputV1 y,
            TensorInputV1 small = {}) noexcept;
};

// Signature validation bounds every index and the number of surviving axes.
// Validate logical dimensions even if the element count happens to be zero.
Code SessionAbiV2::TensorShape::bind(const TensorSignature &sig, TensorInputV1 x,
                                     TensorInputV1 y, TensorInputV1 small) noexcept {
  auto &shape = *this;
  if (x.rank() != sig.rank || (y.present() && y.rank() != sig.rhs_rank))
    return Code::shape_mismatch;
  for (std::uint64_t i = 0; i < sig.rank; ++i) shape.lhs[i] = x.extent(i);
  for (std::uint64_t i = 0; i < sig.rhs_rank; ++i) shape.rhs[i] = y.extent(i);
  const auto matches = [](const auto &small, std::uint64_t small_rank,
                          const auto &large, std::uint64_t offset) {
    // The producer and all projected consumers enforce the same exact
    // contiguous axes. No trailing alignment or singleton expansion.
    for (std::uint64_t i = 0; i < small_rank; ++i)
      if (small[i] != large[offset + i]) return false;
    return true;
  };
  // Check the input domain before removing any axis. On a projected
  // fusion, axis and axis2 still describe the sink and producer, not y.
  const auto mapMatches = [&] {
    if (sig.projectedFusion())
      return matches(shape.rhs, sig.rhs_rank, shape.lhs, sig.projection_axis);
    if (sig.projected()) return matches(shape.rhs, sig.rhs_rank, shape.lhs, sig.axis);
    return !y.present() || shape.lhs == shape.rhs;
  };
  if (sig.mappedSum() && !mapMatches()) return Code::shape_mismatch;
  if (sig.bridged()) {
    // Recheck the third operand against the *input* axes, including
    // the disappearing axis, even if a separate broadcast guard passed.
    if (!small.present() || small.rank() != sig.extra_rank) return Code::shape_mismatch;
    for (std::uint64_t i = 0; i < sig.extra_rank; ++i)
      if (small.extent(i) != shape.lhs[sig.projection_axis + i]) return Code::shape_mismatch;
  }
  switch (sig.op) {
  case TensorOp::BridgedMappedSum:
  case TensorOp::ProjectedMappedSum:
  case TensorOp::MappedSum:
  case TensorOp::Sum:
  case TensorOp::Max:
    break; // Scalar SSA, no rank-zero tensor allocation.
  case TensorOp::BridgedMappedSumAxis:
  case TensorOp::ProjectedMappedSumAxis:
  case TensorOp::MappedSumAxis:
  case TensorOp::SumAxis:
  case TensorOp::MaxAxis:
  case TensorOp::Contract:
    if (sig.op == TensorOp::Contract && shape.lhs[sig.axis] != shape.rhs[sig.axis2])
      return Code::shape_mismatch;
    for (std::uint64_t i = 0; i < sig.rank; ++i)
      if (i != sig.axis) shape.output[shape.rank++] = shape.lhs[i];
    if (sig.op == TensorOp::Contract) {
      for (std::uint64_t i = 0; i < sig.rhs_rank; ++i)
        if (i != sig.axis2) shape.output[shape.rank++] = shape.rhs[i];
    }
    break;
  case TensorOp::Broadcast:
    if (!matches(shape.lhs, sig.rank, shape.rhs, sig.axis)) return Code::shape_mismatch;
    shape.output = shape.rhs;
    shape.rank = sig.rhs_rank;
    break;
  case TensorOp::SwapAxes:
    shape.output = shape.lhs;
    shape.rank = sig.rank;
    std::swap(shape.output[sig.axis], shape.output[sig.axis2]);
    break;
  case TensorOp::ScalarSub:
  case TensorOp::ScalarDiv:
  case TensorOp::ScalarSqrt:
  case TensorOp::ScalarIterate:
  case TensorOp::TensorIterate:
  case TensorOp::ContractIterate:
  case TensorOp::SlicedContractIterate:
  case TensorOp::ScalarExp:
    return Code::invalid_value;
  case TensorOp::ReshapeLike: {
    // Both shapes are dense. Check all dimensions, including products with
    // a late zero, before allocating a separate row-major result.
    std::size_t source = 0, target = 0;
    auto code = rankedExtent(sig.rank, shape.lhs.data(), source);
    if (code != Code::ok) return code;
    code = rankedExtent(sig.rhs_rank, shape.rhs.data(), target);
    if (code != Code::ok) return code;
    if (source != target) return Code::shape_mismatch;
    shape.output = shape.rhs;
    shape.rank = sig.rhs_rank;
    break;
  }
  case TensorOp::SelectCmp:
  case TensorOp::ProjectedMapPair:
  case TensorOp::MapPair: // Both opcode bytes are arithmetic, never axis indices.
  case TensorOp::Add:
  case TensorOp::Mul:
  case TensorOp::Sub:
  case TensorOp::Div:
  case TensorOp::Sqrt:
  case TensorOp::Exp:
    if (!mapMatches()) return Code::shape_mismatch;
    shape.output = shape.lhs;
    shape.rank = sig.rank;
    break;
  }
  return Code::ok;
}

namespace {
// Host expf may signal range errors through errno as well as FP status.
// Preserve the caller's errno even on a failed validation after invocation.
struct RestoreExpErrno {
  bool active;
  int saved;
  explicit RestoreExpErrno(bool host_exp) noexcept : active(host_exp), saved(host_exp ? errno : 0) {}
  ~RestoreExpErrno() { if (active) errno = saved; }
};
} // namespace

Status SessionAbiV2::strictScalarMap(Frontier f, std::uint64_t spec, float x,
                                     float y, float &out) noexcept {
  return invokeStrictScalar(f, spec, x, y, nullptr, out);
}

Status SessionAbiV2::strictIterate(Frontier f, float initial, float invariant,
                                    std::uint64_t steps, float &out) noexcept {
  return invokeStrictScalar(f, tensorSpec(TensorOp::ScalarIterate, 0),
                            initial, invariant, &steps, out);
}

Status SessionAbiV2::invokeStrictScalar(Frontier f, std::uint64_t spec, float x, float y,
                                        const std::uint64_t *steps, float &out) noexcept {
  const TensorSignature sig(spec);
  const bool host_exp = sig.op == TensorOp::ScalarExp;
  RestoreExpErrno restore_errno(host_exp);
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f, options_.candidate, Implementation::none,
                       host_exp ? Numeric::host_libm_f32 : Numeric::strict_f32};
  const auto reject = [&](Code code) {
    candidate_report_.code = code;
    return fail(code, f);
  };
  if (steps ? !sig.iterationValid() : !sig.scalarValid()) return reject(Code::invalid_value);
  // The generated SCF loop uses a signed i64 upper bound and unit step.
  // Check *here*, including for a dead result, after all earlier frontiers.
  if (steps && *steps > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
    return reject(Code::extent_overflow);
  if (options_.candidate != Candidate::generated_strict)
    return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  (void)x; (void)y; (void)out;
  return reject(Code::candidate_unavailable);
#else
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);
  float value = 0.0F;
  const bool unary = host_exp || sig.op == TensorOp::ScalarSqrt;
  candidate_report_.actual = steps ? Implementation::generated_strict_scalar_iterate :
      host_exp ? Implementation::generated_host_libm_scalar_exp : Implementation::generated_strict_scalar_map;
  candidate_report_.invocation_attempted = true;
  candidate_report_.actual_threads = 1;
  // Only the ScalarIterate tag assigns the private x_dims slot to a single
  // count; no pointer to a descriptor or user memory crosses the call.
  const auto issued = __matcore_strict_tensor_v2(f, spec, &x, nullptr, &value,
                                                steps, nullptr, unary ? 0.0F : y, nullptr);
  const bool unchanged = fp.controlsUnchanged();
  fp.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (issued != 1 || !unchanged) return reject(Code::candidate_failure);
  out = value;
  candidate_report_.value_issued = true;
  return succeed(f);
#endif
}

Status SessionAbiV2::strictIterateTensor(Frontier f, std::uint64_t spec, const Value &initial,
                                         float invariant, std::uint64_t count, Value &out) noexcept {
  return strictIterateTensorInput(f, spec, TensorInputV1{&initial}, invariant, count, out);
}

Status SessionAbiV2::strictIterateTensorInput(Frontier f, std::uint64_t spec, TensorInputV1 initial,
                                              float invariant, std::uint64_t count, Value &out) noexcept {
  return invokeTensorIteration(IterationBody::Pointwise, f, spec, initial, invariant,
                               nullptr, count, out);
}

Status SessionAbiV2::strictIterateTensorField(Frontier f, std::uint64_t spec, const Value &initial,
                                              const Value &invariant, std::uint64_t count,
                                              Value &out) noexcept {
  return invokeTensorIteration(IterationBody::Pointwise, f, spec, TensorInputV1{&initial},
                               0.0F, &invariant, count, out);
}

Status SessionAbiV2::strictIterateContract(Frontier f, std::uint64_t spec, const Value &initial,
                                           const Value &matrix, std::uint64_t count,
                                           Value &out) noexcept {
  return invokeTensorIteration(IterationBody::Contract, f, spec, TensorInputV1{&initial},
                               0.0F, &matrix, count, out);
}

Status SessionAbiV2::invokeTensorIteration(IterationBody body, Frontier f, std::uint64_t spec,
                                           TensorInputV1 initial,
                                           float scalar, const Value *field, std::uint64_t count,
                                           Value &out) noexcept {
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f, options_.candidate, Implementation::none, Numeric::strict_f32};
  const auto reject = [&](Code code) {
    candidate_report_.code = code;
    return fail(code, f);
  };
  const TensorSignature sig(spec);
  const bool contract = body == IterationBody::Contract;
  if (!(contract ? sig.contractIterationValid() : sig.tensorIterationValid()) ||
      (sig.rhs_rank != 0) != (field != nullptr) ||
      !initial.valid(this, status_.publications) || &out == initial.owner() ||
      (field && (initial.borrowed_ || !field->valid() || &out == field)))
    return reject(Code::invalid_value);
  if (initial.rank() != sig.rank || (field && field->rank() != sig.rhs_rank))
    return reject(Code::shape_mismatch);
  std::array<std::uint64_t, maxTensorRank> dims{};
  for (std::uint64_t i = 0; i < sig.rank; ++i) {
    dims[i] = initial.extent(i);
    if (field && !contract && field->extent(i) != dims[i]) return reject(Code::shape_mismatch);
  }
  if (contract) {
    // Both the reduction and the surviving edge must match. An empty
    // interior dimension never excuses a shape-changing backedge.
    const auto edge = dims[sig.axis ? sig.rank - 1 : 0];
    if (field->rows() != edge || field->columns() != edge) return reject(Code::shape_mismatch);
  }
  // The trip count is independent of cardinality. Even an empty domain
  // must reject a count outside the signed SCF loop's range at this site.
  if (count > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
    return reject(Code::extent_overflow);
  if (options_.candidate != Candidate::generated_strict)
    return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  (void)scalar;
  return reject(Code::candidate_unavailable);
#else
  std::size_t elements = 0;
  auto code = rankedExtent(sig.rank, dims.data(), elements);
  if (code != Code::ok) return reject(code);
  const auto available = initial.borrowed_ ? initial.loan_->count_
                                           : initial.owned_->storage_->elements.size();
  std::size_t field_elements = elements;
  if (contract) {
    code = extent(field->rows(), field->columns(), field_elements);
    if (code != Code::ok) return reject(code);
  }
  if (elements != available || (field && field->storage_->elements.size() != field_elements))
    return reject(Code::invalid_value);
  Value result, scratch;
  const bool execute = count && elements;
  if (execute || initial.borrowed_) {
    code = allocateRanked(sig.rank, dims.data(), elements, result);
    if (code != Code::ok) return reject(code);
    // The issued loop ends in the full result. Only the sliced tag may
    // reuse one right-edge row across independent prefix coordinates.
    if (contract && count > 1 && elements) {
      if (sig.slicedContractIterationValid()) {
        const auto edge = dims[sig.rank - 1]; // bounded by the nonempty state
        code = allocateRanked(1, &edge, edge, scratch);
      } else {
        code = allocateRanked(sig.rank, dims.data(), elements, scratch);
      }
      if (code != Code::ok) return reject(code);
    }
  }
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);
  if (!execute) {
    // Only an immutable owner can be retained. Copy a nonempty loan bit for
    // bit before any later publication; an empty loan needs just its shape.
    candidate_report_.actual = count ? Implementation::empty_output : Implementation::zero_iterations;
    if (const auto *owner = initial.owner())
      result = *owner;
    else if (elements)
      std::memcpy(result.storage_->elements.data(), initial.data(), elements * sizeof(float));
  } else {
    candidate_report_.actual = contract ? Implementation::generated_strict_contract_iterate
                                        : Implementation::generated_strict_tensor_iterate;
    candidate_report_.invocation_attempted = true;
    candidate_report_.actual_threads = 1;
    // x_dims fixes the state shape and implies the entire invariant
    // shape. y_dims points to just one checked count, never a shape.
    const TensorExtraV2 extra{{nullptr, nullptr},
                              scratch.valid() ? scratch.storage_->elements.data() : nullptr};
    if (__matcore_strict_tensor_v2(f, spec, initial.data(), field ? field->data() : nullptr,
                                   result.storage_->elements.data(), dims.data(), &count,
                                   scalar, extra.scratch ? &extra : nullptr) != 1)
      code = Code::candidate_failure;
  }
  if (!fp.controlsUnchanged()) code = Code::candidate_failure;
  fp.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (code != Code::ok) return reject(code);
  out = std::move(result);
  candidate_report_.value_issued = true;
  return succeed(f);
#endif
}

Status SessionAbiV2::checkBroadcast(Frontier f, std::uint64_t spec,
                                    const Value &small, const Value &like) noexcept {
  return checkTensorProducer(f, spec, TensorInputV1{&small}, TensorInputV1{&like},
                             ProducerGuard::Broadcast);
}

Status SessionAbiV2::checkBroadcastInputs(Frontier f, std::uint64_t spec,
                                          TensorInputV1 small, TensorInputV1 like) noexcept {
  return checkTensorProducer(f, spec, small, like, ProducerGuard::Broadcast);
}

Status SessionAbiV2::checkMap(Frontier f, std::uint64_t spec,
                              const Value &x, const Value &y) noexcept {
  return checkMapInputs(f, spec, TensorInputV1{&x}, TensorInputV1{&y});
}

Status SessionAbiV2::checkMapInputs(Frontier f, std::uint64_t spec,
                                    TensorInputV1 x, TensorInputV1 y) noexcept {
  return checkTensorProducer(f, spec, x, y, ProducerGuard::Map);
}

Status SessionAbiV2::checkScalarRhsMap(Frontier f, std::uint64_t spec,
                                       const Value &x) noexcept {
  return checkTensorProducer(f, spec, TensorInputV1{&x}, {}, ProducerGuard::ScalarRhsMap);
}

Status SessionAbiV2::checkScalarRhsMapInput(Frontier f, std::uint64_t spec,
                                           TensorInputV1 x) noexcept {
  return checkTensorProducer(f, spec, x, {}, ProducerGuard::ScalarRhsMap);
}

Status SessionAbiV2::checkTensorProducer(Frontier f, std::uint64_t spec,
                                         TensorInputV1 x, TensorInputV1 y, ProducerGuard guard) noexcept {
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f, options_.candidate, Implementation::none, Numeric::strict_f32};
  const auto reject = [&](Code code) {
    candidate_report_.code = code;
    return fail(code, f);
  };
  const TensorSignature sig(spec);
  const bool matches = guard == ProducerGuard::Broadcast
      ? sig.op == TensorOp::Broadcast && !x.borrowed_
      : sig.binaryMap() && !sig.projected() &&
        ((guard == ProducerGuard::Map && sig.rhs_rank != 0) ||
         (guard == ProducerGuard::ScalarRhsMap && sig.rhs_rank == 0));
  if (!matches || !sig.valid() || y.present() != (sig.rhs_rank != 0) ||
      !x.valid(this, status_.publications) ||
      (y.present() && !y.valid(this, status_.publications)))
    return reject(Code::invalid_value);
  TensorShape shape;
  auto code = shape.bind(sig, x, y);
  if (code != Code::ok) return reject(code);
  if (options_.candidate != Candidate::generated_strict)
    return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  return reject(Code::candidate_unavailable);
#else
  // Retain the logical footprint, numerical scope and failure frontier
  // without allocating or materializing. Only the consumer invokes a leaf.
  std::size_t count = 0;
  code = rankedExtent(shape.rank, shape.output.data(), count);
  if (code != Code::ok) return reject(code);
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);
  const bool unchanged = fp.controlsUnchanged();
  fp.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (!unchanged) return reject(Code::candidate_failure);
  return succeed(f);
#endif
}

Status SessionAbiV2::strictTensor(Frontier f, std::uint64_t spec, const Value &x,
                                  const Value *y, float scalar_rhs, Value *out,
                                  float *scalar_out, const Value *aux0,
                                  const Value *aux1) noexcept {
  return strictTensorInputs(f, spec, TensorInputV1{&x}, TensorInputV1{y}, scalar_rhs,
                            out, scalar_out, TensorInputV1{aux0}, TensorInputV1{aux1});
}

Status SessionAbiV2::strictTensorInputs(Frontier f, std::uint64_t spec, TensorInputV1 x,
                                        TensorInputV1 y, float scalar_rhs, Value *out,
                                        float *scalar_out, TensorInputV1 aux0,
                                        TensorInputV1 aux1) noexcept {
  const TensorSignature sig(spec);
  const bool host_exp = sig.op == TensorOp::Exp;
  RestoreExpErrno restore_errno(host_exp);
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f, options_.candidate, Implementation::none,
                       host_exp ? Numeric::host_libm_f32 : Numeric::strict_f32};
  const auto reject = [&](Code code) {
    candidate_report_.code = code;
    return fail(code, f);
  };
  const bool scalar = sig.op == TensorOp::Sum || sig.op == TensorOp::Max ||
                      sig.op == TensorOp::MappedSum || sig.op == TensorOp::ProjectedMappedSum ||
                      sig.op == TensorOp::BridgedMappedSum;
  const bool select = sig.op == TensorOp::SelectCmp;
  const bool bridge = sig.bridged();
  const auto epoch = status_.publications;
  if (!sig.valid() || y.present() != (sig.rhs_rank != 0) ||
      ((sig.projected() || sig.projectedFusion()) && (x.borrowed_ || y.borrowed_)) ||
      ((sig.projected() || sig.fusedMap()) && out && (out == x.owner() || out == y.owner())) ||
      aux0.present() != (select || bridge) || aux1.present() != select ||
      (bridge && (aux0.borrowed_ || (out && out == aux0.owner()))) ||
      (aux0.present() && !aux0.valid(this, epoch)) || (aux1.present() && !aux1.valid(this, epoch)) ||
      (scalar_out != nullptr) != scalar || (out != nullptr) == scalar ||
      !x.valid(this, epoch) || (y.present() && !y.valid(this, epoch)))
    return reject(Code::invalid_value);
  TensorShape shape;
  auto code = shape.bind(sig, x, y, bridge ? aux0 : TensorInputV1{});
  if (code != Code::ok) return reject(code);
  // Both arms are eager operands, even for empty domains or constant masks.
  if (select) {
    for (const auto arm : {aux0, aux1}) {
      if (arm.rank() != shape.rank) return reject(Code::shape_mismatch);
      for (std::uint64_t i = 0; i < shape.rank; ++i)
        if (arm.extent(i) != shape.output[i]) return reject(Code::shape_mismatch);
    }
  }
  if (options_.candidate != Candidate::generated_strict)
    return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  (void)scalar_rhs;
  return reject(Code::candidate_unavailable);
#else
  // Removing a zero reduction axis can expose an unrepresentable result even
  // when both input footprints are empty. Check before allocating or issuing.
  std::size_t count = 1;
  float reduced = 0.0F;
  Value owned;
  if (!scalar) {
    code = rankedExtent(shape.rank, shape.output.data(), count);
    if (code != Code::ok) return reject(code);
    code = allocateRanked(shape.rank, shape.output.data(), count, owned);
    if (code != Code::ok) return reject(code);
  }
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);
  if (!count) {
    candidate_report_.actual = Implementation::empty_output;
  } else if (x.borrowed_ ? x.loan_->count_ == 0 : x.owned_->storage_->elements.empty()) {
    // Only a reduction with K=0 can have a nonempty result from empty x.
    // Sums and contractions keep the value-initialized positive zero.
    if (sig.op == TensorOp::Max || sig.op == TensorOp::MaxAxis) {
      candidate_report_.actual = Implementation::empty_maximum;
      reduced = -std::numeric_limits<float>::infinity();
      if (!scalar) std::fill_n(owned.storage_->elements.data(), count, reduced);
    } else {
      candidate_report_.actual = Implementation::zero_reduction;
    }
  } else {
    candidate_report_.actual = host_exp ? Implementation::generated_host_libm_exp
                                        : Implementation::generated_strict_tensor;
    candidate_report_.invocation_attempted = true;
    candidate_report_.actual_threads = 1;
    // ReshapeLike receives the shape witness, never its element buffer.
    const auto *rhs = y.present() && sig.op != TensorOp::ReshapeLike ? y.data() : nullptr;
    const TensorExtraV2 extra{{aux0.present() ? aux0.data() : nullptr,
                               aux1.present() ? aux1.data() : nullptr}, nullptr};
    if (__matcore_strict_tensor_v2(
            f, spec, x.data(), rhs,
            scalar ? &reduced : owned.storage_->elements.data(), shape.lhs.data(),
            y.present() ? shape.rhs.data() : nullptr, scalar_rhs, select || bridge ? &extra : nullptr) != 1)
      code = Code::candidate_failure;
  }
  if (!fp.controlsUnchanged()) code = Code::candidate_failure;
  fp.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (code != Code::ok) return reject(code);
  if (scalar) *scalar_out = reduced;
  else *out = std::move(owned);
  candidate_report_.value_issued = true;
  return succeed(f);
#endif
}

Status SessionAbiV2::consumeTensor(Frontier f, std::uint64_t spec, Value &x,
                                   const Value *y, float scalar_rhs, Value &out) noexcept {
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f, options_.candidate, Implementation::none, Numeric::strict_f32};
  const auto reject = [&](Code code) {
    candidate_report_.code = code;
    return fail(code, f);
  };
  const TensorSignature sig(spec);
  if (!sig.binaryMap() || !sig.valid() || sig.projected() || (y != nullptr) != (sig.rhs_rank != 0) ||
      !x.valid() || (y && !y->valid()) || &out == &x || &out == y || out.valid() ||
      x.storage_->references.load(std::memory_order_acquire) != 1)
    return reject(Code::invalid_value);
  TensorShape shape;
  auto code = shape.bind(sig, TensorInputV1{&x}, TensorInputV1{y});
  if (code != Code::ok) return reject(code);
  if (options_.candidate != Candidate::generated_strict)
    return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  (void)scalar_rhs;
  return reject(Code::candidate_unavailable);
#else
  std::size_t count = 0;
  code = rankedExtent(shape.rank, shape.output.data(), count);
  if (code != Code::ok) return reject(code);
  if (count != x.storage_->elements.size() || (y && count != y->storage_->elements.size()))
    return reject(Code::invalid_value);
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);

  // x and y may be two uses of the very same handle. Capture both views
  // before moving the sole owner. Never expose partially overwritten bytes.
  auto *data = x.storage_->elements.data();
  const auto *rhs = y ? y->data() : nullptr;
  Value scratch = std::move(x);
  if (!count) {
    candidate_report_.actual = Implementation::empty_output;
  } else {
    candidate_report_.actual = Implementation::generated_strict_tensor;
    candidate_report_.invocation_attempted = true;
    candidate_report_.actual_threads = 1;
    if (__matcore_strict_tensor_v2(f, spec, data, rhs, data, shape.lhs.data(),
                                   y ? shape.rhs.data() : nullptr, scalar_rhs, nullptr) != 1)
      code = Code::candidate_failure;
  }
  if (!fp.controlsUnchanged()) code = Code::candidate_failure;
  fp.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (code != Code::ok) return reject(code);
  out = std::move(scratch);
  candidate_report_.value_issued = true;
  return succeed(f);
#endif
}

namespace {
// The private implementation, not a caller descriptor or an inferred rank,
// determines the strong slot. Older kits own only their original signatures.
struct MapSlot {
  unsigned rank;
  bool tensor_rhs;
  bool dense_only;
};
constexpr MapSlot mapSlot(Implementation p) {
  using I=Implementation;
  switch (p) {
  case I::vector_add_vv:
  case I::vector_mul_vv: return {1,true,false};
  case I::vector_add_vs:
  case I::vector_mul_vs: return {1,false,false};
  case I::matrix_add_vs: return {2,false,false};
  case I::matrix_mul_vv: return {2,true,false};
  case I::matrix_add_vv: return {2,true,true};
  case I::matrix_mul_vs: return {2,false,true};
  case I::rank3_add: return {3,true,false};
  case I::rank3_mul_vv: return {3,true,true};
  case I::rank3_add_vs:
  case I::rank3_mul_vs: return {3,false,true};
  default: return {0,false,false};
  }
}
}
template<Implementation P, class Right>
Status SessionAbiV2::checkedMap(Frontier f, const Value &x, Right rhs, Numeric n, Value &out) noexcept {
  constexpr unsigned rank=mapSlot(P).rank;
  constexpr bool vv=mapSlot(P).tensor_rhs;
  static_assert(rank>=1 && rank<=3);
  static_assert(vv ? std::is_same_v<Right,const Value *> : std::is_same_v<Right,float>);
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f,options_.candidate,Implementation::none,n};
  auto reject = [&](Code c) { candidate_report_.code=c; return fail(c,f); };
  if (!x.valid()) return reject(Code::invalid_value);
  if constexpr (vv) if (!rhs->valid()) return reject(Code::invalid_value);
  if (x.rank()!=rank) return reject(Code::shape_mismatch);
  if constexpr (vv) if (rhs->rank()!=rank) return reject(Code::shape_mismatch);
  std::array<std::uint64_t,rank> dims{};
  for (unsigned i=0;i<rank;++i) {
    dims[i]=x.extent(i);
    if constexpr (vv) if (rhs->extent(i)!=dims[i]) return reject(Code::shape_mismatch);
  }
  if (n!=Numeric::strict_f32 && n!=Numeric::reassociate_f32) return reject(Code::invalid_value);
  if (n!=Numeric::strict_f32 || options_.candidate!=Candidate::generated_strict) return reject(Code::candidate_incompatible);
#if defined(MDSLC_CLOSED_HOST_TESTING)
  if (test_candidate_) return reject(Code::candidate_incompatible);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_VECTOR)
  (void)out;
  return reject(Code::candidate_unavailable);
#else
  std::size_t count=0;
#if !defined(MDSLC_CLOSED_HOST_SOURCE_RANK3)
  if constexpr (rank==3) return reject(Code::candidate_unavailable);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX)
  if constexpr (rank==2) return reject(Code::candidate_unavailable);
#endif
#if !defined(MDSLC_CLOSED_HOST_SOURCE_DENSE)
  if constexpr (mapSlot(P).dense_only) return reject(Code::candidate_unavailable);
#endif
  auto code=rankedExtent(rank,dims.data(),count);
  if (code!=Code::ok) return reject(code);
  Value owned;
  code=allocateRanked(rank,dims.data(),count,owned);
  if (code!=Code::ok) return reject(code);
  ScopedFp fp;
  if (!fp.valid()) return reject(Code::unsupported_fp_environment);
  if (!count) candidate_report_.actual=Implementation::empty_output;
  else {
    candidate_report_.actual=P;
    candidate_report_.invocation_attempted=true;
    candidate_report_.actual_threads=1;
    if constexpr (mapSlot(P).dense_only) {
#if defined(MDSLC_CLOSED_HOST_SOURCE_DENSE)
      if constexpr (rank==3) {
        auto a=nonemptyDescriptor<rank>(x,x.storage_->elements.data());
        auto y=nonemptyDescriptor<rank>(owned,owned.storage_->elements.data());
        if constexpr (vv) {
          auto b=nonemptyDescriptor<rank>(*rhs,rhs->storage_->elements.data());
          _mlir_ciface___matcore_strict_rank3_mul_vv_f32_v1(&a,&b,&y);
        } else if constexpr (P==Implementation::rank3_add_vs) {
          _mlir_ciface___matcore_strict_rank3_add_vs_f32_v1(&a,rhs,&y);
        } else _mlir_ciface___matcore_strict_rank3_mul_vs_f32_v1(&a,rhs,&y);
      } else {
        auto a=descriptor(*x.storage_), y=descriptor(*owned.storage_);
        if constexpr (vv) {
          auto b=descriptor(*rhs->storage_);
          _mlir_ciface___matcore_strict_matrix_add_vv_f32_v1(&a,&b,&y);
        } else _mlir_ciface___matcore_strict_matrix_mul_vs_f32_v1(&a,rhs,&y);
      }
#endif
    } else if constexpr (rank==3) {
#if defined(MDSLC_CLOSED_HOST_SOURCE_RANK3)
      auto a=nonemptyDescriptor<rank>(x,x.storage_->elements.data());
      auto b=nonemptyDescriptor<rank>(*rhs,rhs->storage_->elements.data());
      auto y=nonemptyDescriptor<rank>(owned,owned.storage_->elements.data());
      _mlir_ciface___matcore_strict_rank3_add_f32_v1(&a,&b,&y);
#endif
    } else if constexpr (rank==2) {
#if defined(MDSLC_CLOSED_HOST_SOURCE_MATRIX)
      auto a=descriptor(*x.storage_), y=descriptor(*owned.storage_);
      if constexpr (vv) {
        auto b=descriptor(*rhs->storage_);
        _mlir_ciface___matcore_strict_matrix_mul_vv_f32_v1(&a,&b,&y);
      } else _mlir_ciface___matcore_strict_matrix_add_vs_f32_v1(&a,rhs,&y);
#endif
    } else {
      auto a=vectorDescriptor(*x.storage_), y=vectorDescriptor(*owned.storage_);
      if constexpr (vv) {
        auto b=vectorDescriptor(*rhs->storage_);
        if constexpr (P==Implementation::vector_add_vv) _mlir_ciface___matcore_strict_vector_add_vv_f32_v1(&a,&b,&y);
        else _mlir_ciface___matcore_strict_vector_mul_vv_f32_v1(&a,&b,&y);
      } else if constexpr (P==Implementation::vector_add_vs) _mlir_ciface___matcore_strict_vector_add_vs_f32_v1(&a,rhs,&y);
      else _mlir_ciface___matcore_strict_vector_mul_vs_f32_v1(&a,rhs,&y);
    }
  }
  const bool unchanged=fp.controlsUnchanged();
  fp.restore();
  if (!status_) { candidate_report_.code=status_.code; return status_; }
  if (!unchanged) return reject(Code::candidate_failure);
  out=std::move(owned);
  candidate_report_.value_issued=true;
  return succeed(f);
#endif
}
Status SessionAbiV2::elementwiseAdd(Frontier f,const Value &x,const Value &y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::vector_add_vv>(f,x,&y,n,out);
}
Status SessionAbiV2::addRank3(Frontier f,const Value &x,const Value &y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::rank3_add>(f,x,&y,n,out);
}
Status SessionAbiV2::addRank3(Frontier f,const Value &x,float rhs,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::rank3_add_vs>(f,x,rhs,n,out);
}
Status SessionAbiV2::mulRank3(Frontier f,const Value &x,const Value &y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::rank3_mul_vv>(f,x,&y,n,out);
}
Status SessionAbiV2::mulRank3(Frontier f,const Value &x,float rhs,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::rank3_mul_vs>(f,x,rhs,n,out);
}
Status SessionAbiV2::matrixAdd(Frontier f,const Value &x,float rhs,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::matrix_add_vs>(f,x,rhs,n,out);
}
Status SessionAbiV2::matrixAdd(Frontier f,const Value &x,const Value &y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::matrix_add_vv>(f,x,&y,n,out);
}
Status SessionAbiV2::matrixMul(Frontier f,const Value &x,const Value &y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::matrix_mul_vv>(f,x,&y,n,out);
}
Status SessionAbiV2::matrixMul(Frontier f,const Value &x,float rhs,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::matrix_mul_vs>(f,x,rhs,n,out);
}
Status SessionAbiV2::elementwiseAdd(Frontier f,const Value &x,float y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::vector_add_vs>(f,x,y,n,out);
}
Status SessionAbiV2::elementwiseMul(Frontier f,const Value &x,const Value &y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::vector_mul_vv>(f,x,&y,n,out);
}
Status SessionAbiV2::elementwiseMul(Frontier f,const Value &x,float y,Numeric n,Value &out) noexcept {
  return checkedMap<Implementation::vector_mul_vs>(f,x,y,n,out);
}
Status SessionAbiV2::scalarMul(Frontier f, float a, float b, Numeric n, float &out) noexcept {
  return checkedScalar<Implementation::generated_strict_scalar_mul>(f,n,out,a,b,nullptr,nullptr);
}
Status SessionAbiV2::scalarAdd(Frontier f, float a, float b, Numeric n, float &out) noexcept {
  return checkedScalar<Implementation::generated_strict_scalar_add>(f,n,out,a,b,nullptr,nullptr);
}
Status SessionAbiV2::gemmStrictFusedPair(
    Frontier f1, Frontier f2, const Value &a, const Value &b, const Value &d,
    Numeric first, Numeric second, Value &result) noexcept {
  std::uint64_t m = 0, n = 0;
  const auto pairLegality = [&](Numeric numeric) noexcept {
    // Retain original candidate legality before any logical result extent.
    auto code = candidateLegality(options_.candidate, numeric);
    if (code != Code::ok) return code;
    if (numeric != Numeric::strict_f32)
      return Code::candidate_incompatible;
#if defined(MDSLC_CLOSED_HOST_TESTING)
    // An arbitrary callback is not the separately issued combined realization.
    // In particular never inherit single-GEMM injection or assume its failure
    // law matches the CPU leaf or the separately owned fallible GPU worker.
    if (test_candidate_ != nullptr) return Code::candidate_incompatible;
#endif
    switch (options_.candidate) {
    case Candidate::generated_strict:
#if defined(MDSLC_HAS_FUSED_PAIR_CPU_V1)
      return Code::ok;
#else
      return Code::candidate_unavailable;
#endif
    case Candidate::generated_nvvm:
#if defined(MDSLC_CLOSED_HOST_GENERATED_NVVM_FUSED_PAIR)
      return detail::cudaFusedPairImageAvailable();
#else
      return Code::candidate_unavailable;
#endif
    case Candidate::generated_rocdl:
#if defined(MDSLC_CLOSED_HOST_GENERATED_ROCDL_FUSED_PAIR)
      return detail::rocdlFusedPairImageAvailable();
#else
      return Code::candidate_unavailable;
#endif
    default: return Code::candidate_incompatible;
    }
  };
  const bool gpu = options_.candidate == Candidate::generated_nvvm ||
                   options_.candidate == Candidate::generated_rocdl;
  {
    if (!begin(f1)) return status_;
    ActiveCall active(*this);
    candidate_report_ = {f1, options_.candidate, Implementation::none, first};
    const auto rejected = [&](Code code) noexcept {
      candidate_report_.code = code;
      return fail(code, f1);
    };
    // Sanity of this private two-frontier protocol, not a new source predicate.
    if (f1 == std::numeric_limits<Frontier>::max() || f2 != f1 + 1)
      return rejected(Code::invalid_frontier);
    if (!a.valid() || !b.valid()) return rejected(Code::invalid_value);
    if (first != Numeric::strict_f32 && first != Numeric::reassociate_f32)
      return rejected(Code::invalid_value);
    if (a.rank() != 2 || b.rank() != 2 || a.columns() != b.rows()) return rejected(Code::shape_mismatch);
    auto code = pairLegality(first);
    if (code != Code::ok) return rejected(code);
    m = a.rows();
    n = b.columns();
    std::size_t logical_c_elements = 0;
    code = extent(m, n, logical_c_elements);
    if (code != Code::ok) return rejected(code);
    if (gpu && !detail::closedGpuShapeCompatibleV1(m, n, a.columns()))
      return rejected(Code::candidate_incompatible);
    // The original full C allocation opportunity is removed, not its signed
    // dimension/product/byte guards or original FP entry/control/restore.
    // C is unobservable and pure; the combined realization may defer its
    // physical arithmetic until after consumer preconditions. The CPU leaf is
    // no-error/control-preserving. The separately declared GPU realization has
    // one actual fallible shared invocation at f2, not two hidden invocations
    // whose existing errors are relabelled. No hypothetical first launch or
    // failure is claimed; every actual original capability guard stays here.
    // The optimized object's allowed conforming memset has bounded private
    // writes and no recoverable error/arbitrary effects/control changes. This
    // argument does not locate failures of arbitrary providers or interposers.
    ScopedFp environment;
    if (!environment.valid()) return rejected(Code::unsupported_fp_environment);
    const bool unchanged = environment.controlsUnchanged();
    environment.restore();
    if (!unchanged) return rejected(Code::candidate_failure);
    if (!status_) { candidate_report_.code = status_.code; return status_; }
    // Deliberately no invocation_attempted or value_issued claim for guard-only C.
    succeed(f1);
  }
  if (!begin(f2)) return status_;
  ActiveCall active(*this);
  candidate_report_ = {f2, options_.candidate, Implementation::none, second};
  const auto rejected = [&](Code code) noexcept {
    candidate_report_.code = code;
    return fail(code, f2);
  };
  // Do not inspect D or second profile before f1's complete guard retirement.
  if (!d.valid()) return rejected(Code::invalid_value);
  if (second != Numeric::strict_f32 && second != Numeric::reassociate_f32)
    return rejected(Code::invalid_value);
  if (d.rank() != 2 || n != d.rows()) return rejected(Code::shape_mismatch);
  auto code = pairLegality(second);
  if (code != Code::ok) return rejected(code);
  if (gpu) {
    std::size_t logical_e_elements = 0;
    code = extent(m, d.columns(), logical_e_elements);
    if (code != Code::ok) return rejected(code);
    if (!detail::closedGpuShapeCompatibleV1(m, d.columns(), n) ||
        !detail::closedGpuFusedPairCompatibleV1(m, a.columns(), n, d.columns()))
      return rejected(Code::candidate_incompatible);
  }
  Value output, workspace;
  code = allocate(m, d.columns(), output);
  if (code != Code::ok) return rejected(code);
  // Only nonempty work needs scratch. All original logical C checks already
  // occurred even if E or C is empty; never enter a huge zero-output panel loop.
  if (!gpu && !output.storage_->elements.empty() && n != 0) {
    code = allocate(std::min(std::uint64_t{4}, m), n, workspace);
    if (code != Code::ok) return rejected(code);
  }
  ScopedFp environment;
  if (!environment.valid()) return rejected(Code::unsupported_fp_environment);
  if (output.storage_->elements.empty()) {
    candidate_report_.actual = Implementation::empty_output;
  } else if (n == 0) {
    // Consumer zero reduction, not producer K==0. Initialization is +0.
    candidate_report_.actual = Implementation::zero_reduction;
  } else if (options_.candidate == Candidate::generated_nvvm) {
#if defined(MDSLC_CLOSED_HOST_GENERATED_NVVM_FUSED_PAIR)
    candidate_report_.actual = Implementation::generated_nvvm_fused_pair;
    candidate_report_.invocation_attempted = true;
    code = detail::cudaFusedPairCandidate(
        {a.data(), a.rows(), a.columns()}, {b.data(), b.rows(), b.columns()},
        {d.data(), d.rows(), d.columns()},
        {output.storage_->elements.data(), m, d.columns()});
#else
    code = Code::candidate_unavailable;
#endif
  } else if (options_.candidate == Candidate::generated_rocdl) {
#if defined(MDSLC_CLOSED_HOST_GENERATED_ROCDL_FUSED_PAIR)
    candidate_report_.actual = Implementation::generated_rocdl_fused_pair;
    candidate_report_.invocation_attempted = true;
    code = detail::rocdlFusedPairCandidate(
        {a.data(), a.rows(), a.columns()}, {b.data(), b.rows(), b.columns()},
        {d.data(), d.rows(), d.columns()},
        {output.storage_->elements.data(), m, d.columns()});
#else
    code = Code::candidate_unavailable;
#endif
  } else {
#if defined(MDSLC_HAS_FUSED_PAIR_CPU_V1)
    auto a_descriptor = descriptor(*a.storage_);
    auto b_descriptor = descriptor(*b.storage_);
    auto d_descriptor = descriptor(*d.storage_);
    auto e_descriptor = descriptor(*output.storage_);
    auto scratch_descriptor = descriptor(*workspace.storage_);
    candidate_report_.actual = Implementation::generated_strict_fused_pair;
    candidate_report_.invocation_attempted = true;
    candidate_report_.actual_threads = 1;
    // Checked dense private buffers are mutually disjoint and input-disjoint.
    // Inputs may alias. K==0 is legal with empty/null A/B and still computes
    // +0 * D in the consumer; this leaf has no recoverable error/callback.
    _mlir_ciface___matcore_strict_fused_gemm_f32_v1(
        &a_descriptor, &b_descriptor, &d_descriptor, &e_descriptor,
        &scratch_descriptor);
#else
    code = Code::candidate_unavailable;
#endif
  }
  if (!environment.controlsUnchanged()) code = Code::candidate_failure;
  environment.restore();
  if (!status_) { candidate_report_.code = status_.code; return status_; }
  if (code != Code::ok) return rejected(code);
  // Preserve old output on every failure and support output/input handle alias.
  result = std::move(output);
  candidate_report_.value_issued = true;
  return succeed(f2);
}
Status SessionAbiV2::publish(Frontier frontier, const Value &value,
                        ResourceView destination) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  if (!value.valid()) return fail(Code::invalid_value, frontier);
  std::size_t count = 0;
  const auto code = validate(destination, true, count);
  if (code != Code::ok) return fail(code, frontier);
  if (value.rank() != 2 || value.rows() != destination.rows || value.columns() != destination.columns)
    return fail(Code::shape_mismatch, frontier);
  // No allocation, callback, numerical operation or recoverable check follows
  // the first write. Snapshots own their storage, independent of all views.
  if (count != 0)
    std::memmove(destination.data, value.storage_->elements.data(),
                 count * sizeof(float));
  ++status_.publications;
  status_.completed_effect_frontier = frontier;
  return succeed(frontier);
}
Status SessionAbiV2::publishRanked(Frontier frontier, const Value &value,
                                   RankedResourceView destination) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  if (!value.valid()) return fail(Code::invalid_value, frontier);
  std::size_t count = 0;
  const auto code = validate(destination, true, count);
  if (code != Code::ok) return fail(code, frontier);
  if (value.rank() != destination.rank) return fail(Code::shape_mismatch, frontier);
  for (std::uint64_t axis = 0; axis < value.rank(); ++axis)
    if (value.extent(axis) != destination.extents[axis]) return fail(Code::shape_mismatch, frontier);
  // The shape and full destination range have been checked. No fallible
  // action follows the first byte of the publish; all external views MAY alias.
  if (count) std::memmove(destination.data, value.data(), count * sizeof(float));
  ++status_.publications;
  status_.completed_effect_frontier = frontier;
  return succeed(frontier);
}
Status SessionAbiV2::publishScalar(Frontier f, float value, RankedResourceView destination) noexcept {
  if (!begin(f)) return status_;
  ActiveCall active(*this);
  std::size_t count = 0;
  const auto code = validate(destination, true, count);
  if (code != Code::ok) return fail(code, f);
  if (destination.rank != 0) return fail(Code::shape_mismatch, f);
  // A validated rank-zero external tensor holds exactly one f32. Copy its
  // representation; this is publication, not a floating-point operation.
  std::memcpy(destination.data, &value, sizeof(float));
  ++status_.publications;
  status_.completed_effect_frontier = f;
  return succeed(f);
}
Status SessionAbiV2::observe(Frontier frontier, ResourceView view) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  Value storage;
  const auto code = snapshot(view, storage);
  if (code != Code::ok) return fail(code, frontier);
  return appendObservation(frontier, std::move(storage));
}
Status SessionAbiV2::observeRanked(Frontier frontier, RankedResourceView view) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  Value storage;
  const auto code = snapshotRanked(view, storage);
  if (code != Code::ok) return fail(code, frontier);
  return appendObservation(frontier, std::move(storage));
}
Status SessionAbiV2::appendObservation(Frontier frontier, Value &&storage) noexcept {
  try {
    // Record-growth allocation must complete before the effect is retired.
    if (!observations_) {
      if (!allocationAllowed()) return fail(Code::allocation_failure, frontier);
      observations_ = new ObservationBlock;
    }
    if (observations_->values.size() == observations_->values.capacity() && !allocationAllowed())
      return fail(Code::allocation_failure, frontier);
    observations_->values.push_back({frontier, std::move(storage)});
  } catch (...) {
    return fail(Code::allocation_failure, frontier);
  }
  ++status_.observations;
  status_.completed_effect_frontier = frontier;
  return succeed(frontier);
}
Status SessionAbiV2::complete(Frontier frontier) noexcept {
  if (!begin(frontier)) return status_;
  ActiveCall active(*this);
  status_.completed = true;
  return succeed(frontier);
}
Value SessionAbiV2::observation(std::uint64_t index) const noexcept {
  return observations_ && index < observations_->values.size()
             ? observations_->values[index].value : Value{};
}
Frontier SessionAbiV2::observationFrontier(std::uint64_t index) const noexcept {
  return observations_ && index < observations_->values.size()
             ? observations_->values[index].frontier : 0;
}

matcore::mdsl::Result SessionAbiV2::takeResult(
    matcore::mdsl::SourceLocation failure) && noexcept {
  if (active_) {
    fail(Code::reentrant_use, active_frontier_);
    return matcore::mdsl::Result(status_, {}, failure);
  }
  if (result_taken_) {
    Status invalid;
    invalid.code = Code::already_complete;
    return matcore::mdsl::Result(invalid, {}, {});
  }
  if (status_ && !status_.completed) fail(Code::invalid_frontier, 0);
  result_taken_ = true;
  auto *observations = observations_;
  observations_ = nullptr;
  return matcore::mdsl::Result(status_, observations,
                              status_ ? matcore::mdsl::SourceLocation{} : failure);
}

#if defined(MDSLC_CLOSED_HOST_TESTING)
void SessionAbiV2::configureForTesting(TestHooks hooks) noexcept {
  if (active_) { fail(Code::reentrant_use, active_frontier_); return; }
  if (!status_) return;
  if (result_taken_ || status_.completed_frontier != 0 || status_.completed) {
    fail(Code::invalid_frontier, 0);
    return;
  }
  fail_allocation_ = hooks.fail_allocation;
  allocation_attempts_ = 0;
  test_candidate_ = hooks.candidate;
  test_context_ = hooks.context;
}
std::uint64_t SessionAbiV2::allocationAttemptsForTesting() const noexcept {
  return allocation_attempts_;
}
#endif

const char *message(Code code) noexcept {
  switch (code) {
  case Code::ok: return "ok";
  case Code::invalid_frontier: return "frontier must increase in executed order";
  case Code::invalid_value: return "invalid immutable value or numerical profile";
  case Code::invalid_view: return "invalid dense host view";
  case Code::shape_mismatch: return "shape mismatch";
  case Code::extent_overflow: return "extent, byte size or address overflow";
  case Code::insufficient_capacity: return "insufficient declared storage capacity";
  case Code::access_denied: return "publication requires write access";
  case Code::allocation_failure: return "private storage allocation failed";
  case Code::candidate_failure: return "isolated candidate or environment validation failed";
  case Code::unsupported_fp_environment: return "unsupported full floating-point environment adapter";
  case Code::reentrant_use: return "same-session reentry is forbidden";
  case Code::already_complete: return "session is already complete";
  case Code::invalid_candidate: return "unknown compile-trusted candidate request";
  case Code::candidate_unavailable: return "forced candidate unavailable; fallback forbidden";
  case Code::candidate_incompatible: return "forced candidate is incompatible with the numerical, shape or target contract";
  }
  return "unknown closed-host status";
}

const char *implementationName(Implementation implementation) noexcept {
  switch (implementation) {
  case Implementation::none: return "none";
  case Implementation::native_strict: return "closed.native.strict_f32.v1";
  case Implementation::generated_strict: return "closed.generated.strict_f32.mlir21.v1";
  case Implementation::generated_nvvm:
    return "closed.generated.strict_f32.nvvm.sm89.staged.mlir21.v1";
  case Implementation::generated_rocdl:
    return "closed.generated.strict_f32.rocdl.gfx1150.staged.mlir21.v1";
  case Implementation::generated_strict_avx: return "closed.generated.strict_f32.mlir21.avx.v1";
  case Implementation::generated_strict_avx2: return "closed.generated.strict_f32.mlir21.avx2.v1";
  case Implementation::generated_strict_avx512f: return "closed.generated.strict_f32.mlir21.avx512f.v1";
  case Implementation::generated_reassociate:
    return "closed.generated.reassociate_f32.avx2_fma.mlir21.v1";
  case Implementation::generated_strict_fused_pair:
    return "closed.generated.strict_fused_pair_f32.mlir21.row_panel4.v1";
  case Implementation::generated_nvvm_fused_pair:
    return "closed.generated.strict_fused_pair_f32.nvvm.sm89.staged.mlir21.row_panel4.v1";
  case Implementation::generated_rocdl_fused_pair:
    return "closed.generated.strict_fused_pair_f32.rocdl.gfx1150.staged.mlir21.row_panel4.v1";
  case Implementation::generated_strict_gemv_normal: return "closed.generated.strict_gemv_f32.normal.mlir21.v1";
  case Implementation::generated_strict_gemv_transpose: return "closed.generated.strict_gemv_f32.transpose.mlir21.v1";
  case Implementation::generated_strict_dot: return "closed.generated.strict_dot_f32.mlir21.v1";
  case Implementation::generated_strict_scalar_mul: return "closed.generated.strict_scalar_mul_f32.mlir21.v1";
  case Implementation::generated_strict_scalar_add: return "closed.generated.strict_scalar_add_f32.mlir21.v1";
  case Implementation::vector_add_vv: return "closed.generated.strict_vector_add_vv_f32.mlir21.v1";
  case Implementation::vector_add_vs: return "closed.generated.strict_vector_add_vs_f32.mlir21.v1";
  case Implementation::vector_mul_vv: return "closed.generated.strict_vector_mul_vv_f32.mlir21.v1";
  case Implementation::vector_mul_vs: return "closed.generated.strict_vector_mul_vs_f32.mlir21.v1";
  case Implementation::vector_sum: return "closed.generated.strict_vector_sum_f32.mlir21.v1";
  case Implementation::rank3_add: return "closed.generated.strict_rank3_add_f32.mlir21.v1";
  case Implementation::rank3_sum: return "closed.generated.strict_rank3_sum_f32.mlir21.v1";
  case Implementation::matrix_add_vs: return "closed.generated.strict_matrix_add_vs_f32.mlir21.v1";
  case Implementation::matrix_mul_vv: return "closed.generated.strict_matrix_mul_vv_f32.mlir21.v1";
  case Implementation::matrix_sum: return "closed.generated.strict_matrix_sum_f32.mlir21.v1";
  case Implementation::matrix_add_vv: return "closed.generated.strict_matrix_add_vv_f32.mlir21.v1";
  case Implementation::matrix_mul_vs: return "closed.generated.strict_matrix_mul_vs_f32.mlir21.v1";
  case Implementation::rank3_add_vs: return "closed.generated.strict_rank3_add_vs_f32.mlir21.v1";
  case Implementation::rank3_mul_vv: return "closed.generated.strict_rank3_mul_vv_f32.mlir21.v1";
  case Implementation::rank3_mul_vs: return "closed.generated.strict_rank3_mul_vs_f32.mlir21.v1";
  case Implementation::generated_strict_tensor: return "closed.generated.strict_tensor_f32.mlir21.v1";
  case Implementation::generated_host_libm_exp: return "closed.generated.host_libm_exp_f32.mlir21.v1";
  case Implementation::generated_strict_scalar_iterate: return "closed.generated.strict_scalar_iterate_f32.mlir21.v1";
  case Implementation::generated_strict_tensor_iterate: return "closed.generated.strict_tensor_iterate_f32.mlir21.v1";
  case Implementation::generated_strict_contract_iterate: return "closed.generated.strict_contract_iterate_f32.mlir21.v1";
  case Implementation::zero_iterations: return "closed.semantic.zero_iterations.v1";
  case Implementation::generated_strict_scalar_map: return "closed.generated.strict_scalar_map_f32.mlir21.v1";
  case Implementation::generated_host_libm_scalar_exp: return "closed.generated.host_libm_scalar_exp_f32.mlir21.v1";
  case Implementation::empty_maximum: return "closed.semantic.empty_maximum.v1";
  case Implementation::existing_reference: return "cpu.reference.f32.v1";
  case Implementation::authenticated_openblas: return "cpu.external.openblas.f32.v1";
  case Implementation::empty_output: return "closed.semantic.empty_output.v1";
  case Implementation::zero_reduction: return "closed.semantic.zero_reduction.v1";
  case Implementation::test_only: return "test-only-injected-candidate";
  }
  return "invalid";
}

} // namespace matcore::mdslc::runtime::closed_host_v1

namespace matcore::mdsl {
namespace host = mdslc::runtime::closed_host_v1;

Observation::Observation(host::ObservationBlock *block, Shape index) noexcept
    : block_(block), index_(index) { host::retain(block_); }
Observation::Observation(const Observation &other) noexcept
    : Observation(other.block_, other.index_) {}
Observation &Observation::operator=(const Observation &other) noexcept {
  if (this != &other) {
    host::retain(other.block_);
    host::release(block_);
    block_ = other.block_;
    index_ = other.index_;
  }
  return *this;
}
Observation::Observation(Observation &&other) noexcept
    : block_(other.block_), index_(other.index_) {
  other.block_ = nullptr;
  other.index_ = 0;
}
Observation &Observation::operator=(Observation &&other) noexcept {
  if (this != &other) {
    host::release(block_);
    block_ = other.block_;
    index_ = other.index_;
    other.block_ = nullptr;
    other.index_ = 0;
  }
  return *this;
}
Observation::~Observation() noexcept { host::release(block_); }
bool Observation::valid() const noexcept {
  return block_ && index_ < block_->values.size();
}
Shape Observation::rank() const noexcept { return valid() ? block_->values[index_].value.rank() : 0; }
Shape Observation::extent(Shape axis) const noexcept {
  return valid() ? block_->values[index_].value.extent(axis) : 0;
}
Shape Observation::rows() const noexcept { return valid() ? block_->values[index_].value.rows() : 0; }
Shape Observation::columns() const noexcept { return valid() ? block_->values[index_].value.columns() : 0; }
const float *Observation::data() const noexcept { return valid() ? block_->values[index_].value.data() : nullptr; }

Result::Result(Result &&other) noexcept
    : status_(other.status_), observations_(other.observations_), failure_(other.failure_) {
  other.observations_ = nullptr;
  other.status_ = {};
  other.status_.code = Error::invalid_value;
  other.failure_ = {};
}
Result &Result::operator=(Result &&other) noexcept {
  if (this != &other) {
    host::release(observations_);
    status_ = other.status_;
    observations_ = other.observations_;
    failure_ = other.failure_;
    other.observations_ = nullptr;
    other.status_ = {};
    other.status_.code = Error::invalid_value;
    other.failure_ = {};
  }
  return *this;
}
Result::~Result() noexcept { host::release(observations_); }
Shape Result::observation_count() const noexcept {
  return observations_ ? observations_->values.size() : 0;
}
Observation Result::observation(Shape index) const noexcept {
  return index < observation_count() ? Observation(observations_, index) : Observation();
}
} // namespace matcore::mdsl
