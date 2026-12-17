# Distinct costs in the driver and issued regions — 2026-12-17

These are **new untimed diagnostics** on the same Linux x86-64 host as
[the issuance comparison](filter-issuance-20261217.md) and
[the external controls](external-controls-20261217.md). They neither extend
those trials nor convert sample shares into elapsed time. CPU 10, shared
workstation exclusion, perf user cpu-clock IP samples of our own requests,
no system sampling, no call chains. Require ≥2,000 decoded samples per
case, intact receipts and no reported loss. Periodic sampling, phase
alignment, skid and unresolved symbols limit interpretation.

## Compiler cost is not the cost of doing math

Clang/LLVM/MLIR 21.1.8, MDSLC
`61f33f9e4c983c9424e054d31c3f0759e1c41ec7` filter-bank score, policy
none (job 11 control). One fresh installed compiler invocation and
its descendants, 450,000 ns period. The first diagnostic, in a different
working directory, failed the identity gate: 52 of 56 files matched.
No attribution from it. The working directory contributes to source
context in `compiler/lib/frontend/ClosedRegionHostInputs.cpp`; the same
source text is not the same request. A distinct predeclared control held
that directory fixed, still with fresh outputs and scratch. All 56 files
matched the prior request. Neither new library was executed.

Of 13,320 samples **including** 319 unresolved, 11,522 were in
`llvm::SHA256::hashBlock()` in mdslc-region, 186 in its SHA256::update.
This clears the prospective half-of-all-IP threshold. It does not
attribute hashes to a particular caller. Test a bounded exact byte
comparison against a private first capture for large repeatedly checked
inputs. Compare whole compile time and memory, not only hash throughput.
Keep identity digests, full rechecks and rejection of changed bytes;
path/size/mtime caching is not equivalent.

## Execution cost: two very different footprints

Compiler `7b5a6dca2ba9696c2519a489cece89823ea695b4`. New consumer
of the original residual RMS graph DSOs and checked C++ object, including
setup and output/observation checks. H = generated-strict none, C =
project-then-reuse, D = checked Clang. Period 350,000 ns. Small
2×3×4×17 (524,288 calls), large 2×96×8×64 (4,096). One process
per case. Selected **exact symbol** counts in eligible samples:

| Case | All | fegetenv | fesetenv | tensor | memset | memmove | checked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H small | 9,182 | 1,355 | 2,775 | 1,353 | 129 | 173 | — |
| C small | 8,333 | 1,296 | 2,841 | 1,076 | 83 | 190 | — |
| D small | 1,958 | — | — | — | — | — | — |
| H large | 4,298 | 14 | 25 | 1,894 | 1,415 | 844 | — |
| C large | 3,214 | 12 | 30 | 1,357 | 936 | 802 | — |
| D large | 3,124 | 0 | 2 | — | 0 | 766 | 2,228 |

D small **ineligible**, below 2,000. All other cases had zero
unresolved samples. Columns respectively `__GI___fegetenv`,
`__GI___fesetenv`, `__matcore_strict_tensor_v2`,
`__memset_avx512_unaligned_erms`, `__memmove_avx512_unaligned_erms`
and `_Z7checked4Call`. Other symbols omitted.

Small SDK calls justify examining the cost of FP environment protection;
large calls justify testing elimination of redundant initialization and
copies. These addresses cannot identify the originating allocation or
attribute a speedup. A single hoisted FP scope is not justified: see
`compiler/lib/platform/closed_fp_environment_v1.cpp` (capture, neutral
environment, restoration) and `compiler/tests/closed_host/general_adapter_test.cpp`.
At measured `7b5a6dc` the latter injects FP failures separately at a
nonempty projected broadcast and its consumer. A **later** revision
(`61f33f9`) also tests both captures on an empty mapped sum.
The checked external implementation uses a different scope boundary.

## Retained local evidence

In `benchmark_reports/alpha-advancement-20261217/` (ignored), inspect
each saved `attribution.json` with `sha256sum` and compare against the
digests below. The original invocations used `/usr/bin/python3 -IB` in
the indicated directory, with the preparation and result digests. They
check receipts before and after a single decode and exclusively create
their output. Do not rerun in place. These are local diagnostics. The RMS preparation initially rejected a loader
parser on spaces in paths. The first decoder used the wrong receipt key;
the second stopped on D small. The final decoder marks that cell
ineligible without changing the threshold or resampling.

- `compiler-cwd-control/analyze.py`: prepared
  `6a3908ed00d867e57acb5f3e5e667aa34b2649df0c3004416f68a090f2a681c5`,
  result `9344cd5b41a0a68c450c824987e15722b5a861f8644467961711a314fa2ff056`,
  attribution `449141633ef621f4e0ff76d14325328dd5be67cb3a508bf45a9a9b3efbc44bff`.
  Earlier ineligible recording: `compile-profile/`.
- `mix-profile/attribute3.py`: prepared
  `2b18c621436ec5d690a94c752193d81c54a344f1a4830d45823e863cbd16f35b`,
  final `1aef575ff36d769bc936933a7c1517eb562d91eb87cdeccf85fe0d74fbc9baad`,
  attribution `773da94c332fc73a487e51528eb51ffb41c9aa88eeafb664fb8bbfd512f84109`.
