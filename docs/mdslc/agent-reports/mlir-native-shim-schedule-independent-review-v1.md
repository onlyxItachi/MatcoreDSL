# Independent review: native shims and output schedules

Reviewed `078095d0132c0413a8425472167cf00015cb1f5a..c50c0952d4ff605c1898f9ad4981cb9bd24c959c`.
**No blocking production defect found in this scope; no qualified latency improvement.**
This review does not qualify fusion, a new target, or an automatic policy.

## Source and artifact checks

- The optimized profile changes `optnone`/`noinline` only for the named
  bridges and exact Status conversion definition in the separately issued
  helper module, before it links to host code. The ordinary frontend and
  its preprocessor settings, thunk checks, DSO, FP scopes and runtime are
  unchanged. The final LLVM seal covers the profile change. In the actual
  timed ELF, C's read bridge calls memcpy, Session::read and the accessor;
  E's inlined control calls Session::read and tests the status without the
  two redundant calls. This is not evidence that the by-value ABI copy or
  any tensor snapshot disappeared.
- Both checked native GEMM applications still reference the actual typed
  outline. Its moved body passes through the existing strict bufferizer and
  the chosen 5x3 tile/peel Transform to the missing baseline-leaf slot in
  the private DSO. The source identity, issued-body/DSO pairing, original
  guards, increasing scalar K, separate f32 multiply/add and baseline target
  remain intact. Unit-N recipes remain distinct even when code is identical.
  There is no explicit SIMD/ISA dispatch in this increment.
- The tests distinguish the host's same-spelled definitions from eligible
  shims, cover crossed unit-N artifacts, both carry directions, forwarding
  and failure prefixes. Scheduled ASan checks use the matching hybrid
  object's instrumentation, not the scalar reporter pattern. The native
  positive execution/loader/reachability test is not a native memory-fault
  injection result. The corrected proposal test's saved log shows 15.39 s
  and passed; the initial nested-dimension fixture was invalid. Integration
  reported the earlier focused 4/4 and the new schedule/shim passes.
  This review did not run CTest; complete local, installed/relocated and
  exact-head hosted qualification are separate gates.

## Independent reconstruction of timing

I read the completed raw receipts, not just their analysis summaries. The
driver, source, runner and preregistration identities agree with the recorded
clean producer. All 38 shim-phase and 73 schedule-phase frozen-file digests
still matched at review. Every timed subprocess's stdout matches its saved
warmup and five measured aggregates, on CPU 2 with the expected call count
and independent output verification. I checked every ABBA/BAAB launch
position, reconstructed process means from summed wall time/calls, and
recomputed the per-variant raw max/min, 1 ms floor, all eight pairings per
comparison and both 5% thresholds, without invoking the runner's analysis.
The phases are separate; no retiming, trimming or pooling.

| Phase and shape (M/K/N/P) | Evidence | Preregistered result |
| --- | --- | --- |
| Shims, 2/3/4/2 | 16 processes; lowest aggregate 5.185 ms; raw spreads C 1.041, E 1.198. Seven E/C ratios were at most 0.95; one was 0.99019. | No demonstrated directional separation; not equivalence. |
| Shims, 33/35/37/31 | 16 processes; lowest 4.839 ms; raw spreads C 1.743, E 1.804. | Inconclusive. |
| Schedules, 2/3/4/2 | 80 processes; lowest 5.590 ms; largest raw spread 1.519 (U). | All five comparisons inconclusive. |
| Schedules, 33/35/37/31 | 80 processes; lowest 3.928 ms; largest raw spread 1.743 (V). | All five comparisons inconclusive. |

All 12 native bundle files, including the math DSO, were byte-identical for
C/E. Hybrid/native T/U and V/W had byte-identical matched leaf LLVM,
object, manifest, Transform and scheduled payload. The large-cell W/U
0.327–0.392 and U/C 2.401–2.525 are descriptive ranges from an unstable
cell, not qualified wins or regressions. The protocol measures an owning
whole-region call, not isolated kernel throughput or a portable cost model.

Retained local receipt SHA-256 (campaign directory
`/home/hamza-usta/mdslc-work/mlir-native-optimization-v1`):

- `timing-shims-c50c095/evidence.json`: `86e78ed4e0bc936aa62a8d378db7d74fdab47189363195b606d94ffd27ad75a1`.
- `timing-schedules-c50c095/evidence.json`: `3303a8769424d296d32d8a5c6badb60f69431f20ba900b30c9dd69e206596efd`.
