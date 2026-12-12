# Scalar admission and witness: independent review, 2026-12-07

Integrated revision `46b44b6791cbabd78818493532ea90597c7c2b4f`.
Reviewed another author's frontend, neutral Program, witness and legacy
policy changes (`db32b74`, `ba8f32c`, `b2f0b76`). The runtime, leaf issuer
and relink kit were contributed by this reviewer and are **not** claimed
as independent review here.

- Frontend scalar-by-value parameters and mathematical results share the
  same fresh value-ID counter. Shape/resource IDs inhabit separate typed
  namespaces. Calls must resolve to physically owned header declarations;
  rank-zero view admission requires its exact full specialization, not a
  foreign specialization of the primary. Ordinary f32 parameters are not
  rank-zero tensor handles. Numeric promotions, user conversions and nested
  arithmetic expressions cannot be removed as harmless argument wrappers.
- The Program and witness independently check operand dominance, fresh
  logical result IDs, DOT vector rank/compatible extents, and f32 scalar
  operands. The witness binds the checked order token, strict rounding,
  no contraction and the distinction between DOT's increasing-K recurrence
  and non-reducing scalar operations. Publishing an immediate scalar to
  rank-zero storage is a checked effect; it is not a host store at admission.
  Hybrid and historical forward/pair optimizations refuse unsupported typed
  bodies, including unused scalar parameters.
- **Finding, corrected:** source parameter ordinals were unique but not
  bounded by the formal list. For example, changing one ordinal to an
  otherwise unused 99 could pass both structural verifiers despite there
  being fewer than 100 formals. `4d71f3f` requires the heterogeneous ordinals
  to form a permutation of `[0,N)`; both test layers challenge resource,
  shape and scalar ordinals at exactly N. The genuine frontend seal always
  used sequential indices, and the verifier still grants no imported-source
  authority. Diff inspected; the new tests were **not run by this reviewer**.

## Hosted snapshot, not scalar qualification

These were in-flight, exact-head observations rather than final counts. Each
remote synthetic merge tree matched its full PR-head tree; the base was an
ancestor. No check had failed. Counts include duplicate workflows when present.

| PR and head | Synthetic / common tree | Status at snapshot | Completed log evidence sampled |
| --- | --- | --- | --- |
| #149 `85aa2f8` | `e4734a6` / `f3505a9` | 34 success, 7 running | [PR ASan](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47698901292/job/146238155466): broad 237 and direct 11, zero skips; duplicate PR and push ASan agree. Required-BLAS 373, parameterized 357 and push Debug 363 had no selected skips. |
| #150 `dc32a2d` | `1931c87` / `2fbd0e8` | 12 success, 14 running | [ARM row-contiguous](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47701020948/job/146244888209): 132/44/4, zero skips; Windows 53/33/1/2, zero skips. Direct 12 pending. |
| #151 `d792cdd` | `b6d398e` / `5486605` | 6 success, 17 running, 3 queued | Windows 54/34/1/2: packed AVX-512 skipped once in each of the first two groups. [Required-BLAS, MLIR off](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47702928850/job/146250860966): 94 selected, one packed AVX-512 skip. Push TSan 4, no skips. Broad 241 and direct 17 pending. |

No scalar producer execution, performance, hosted scalar gate or PR merge
recommendation follows from that snapshot.
