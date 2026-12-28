# Alpha engineering evidence: 17 December 2026

One Linux x86-64 workstation. Follow each link for the tested revision,
thread settings, comparison unit, gates, retained failures and receipt
identities. These are **separate** experiments, not one ranking. Rebuilding
a historical source, issuing a shared library and timing a warm call answer
different questions. No automatic policy, general parity or release decision
follows from this set.

## What a consumer can exercise

- [Five external clients](../../mdslc/agent-reports/installed-clients-20261217.md):
  relocated SDK, independent callers including a bounded ATen integration.
- [Two unseen programs](../../mdslc/agent-reports/authoring-study-20261217.md):
  independent authors using the same installed tools. No evidence of a
  skill or model advantage. The [writing guide](../../mdslc/WRITING_REGIONS.md)
  describes the current surface, not the frozen study packet.

## Read comparisons by boundary

Question | Finding and scope
---|---
Did the old native kernels regress? | [Forced native replay](native-replay-20261217.md): no qualified direction; just 2/25 cross-revision comparisons met the bounded stability test. Not proof of preservation. Only two current-build contrasts against OpenBLAS qualified, both losses for packed AVX2. [AVX-512 widening](avx512-widening-replay-20261217.md) was inconclusive.
How does executable MLIR compare to hybrid and Clang? | [External controls](external-controls-20261217.md): all 26 two-GEMM contrasts inconclusive; standalone vector timing invalid. Separate RMS measurements retained. [Bilinear score](bilinear-20261217.md): the generated caller lost to the checked Clang control on all three shapes.
Does removing temporaries help? | [Map + sum](map-sum-20261217.md): lower whole-call latency in three cases, one inconclusive. [CPU ATen axis calls](aten-axis-20261217.md) include different allocation and numerical obligations; descriptive only.
Does that transfer to larger graphs? | [Filter bank](filter-bank-20261217.md): combining projection with reuse helped at the larger size but did not catch checked Clang. [Packed projection/reuse](packed-projection-reuse-20261217.md) and [last-use retirement](packed-retirement-20261217.md) have separate paired decisions. Avoid extrapolating to arbitrary policy combinations.
Does compilation or execution dominate? | [Repeated issuance](filter-issuance-20261217.md) covers fresh driver processes, not hot calls. [Sampled profiles](profile-diagnostics-20261217.md) identify driver hashing, FP environment and memory routines; an instruction sample fraction is not a speedup estimate.

## Repeating the work

Start with the [installed consumer checks](../../mdslc/agent-reports/installed-controls-v1.md).
Use a new output directory and the checkout and build profile specified by
each experiment. The repository ships source examples, controls and reviewed
summaries. Full trial bundles in the operator's ignored `benchmark_reports/`
are **not** included. The recorded SHA-256 values can check copies of those
bundles; they do not reconstruct them. A fresh run on another machine or
with changed libraries is new evidence, not replay of a historical latency.
The workstation's libc/libm changed since recording. As in the
[retirement audit](packed-retirement-20261217.md), recomputing recorded
rows does not establish a clean environment replay.
