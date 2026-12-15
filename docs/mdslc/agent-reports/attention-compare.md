# Packed attention residuals: CPU comparison harness

The [standalone host](../../../compiler/examples/experimental/attention_compare.cpp)
links two shared regions from the same installed C++20 SDK. Use only the
region and its declarations from `attention_residuals.mdsl` (through the
closing brace, line 43 here). Rename `pipeline` to `history` and `recycle`,
respectively. Issue each with `--shared-region --pipeline mlir-native
--candidate generated-strict`, its matching `--region` and `libNAME.so`.
Add `--optimization reuse-last-use` only to recycle. The host file gives
the exact Clang 21 link flags and single-CPU taskset command.

- N: unchecked native C++ token loop on disjoint buffers, including a copy
  into preallocated snapshot storage. No descriptor, alias, exception,
  failure-prefix or FP-environment management. Not a checked substitute.
- H and R: full calls including private allocation, reads, numerical scopes,
  publication, owning observation, status check and Result destruction.
  Only H versus R isolates the requested optimization.
- Before and after timing, compare publication and observations bitwise
  against a source-major binary32 oracle with double intermediates and
  host expf on the fixed finite inputs. Check the regions' observation after
  overwriting the output. Each batch also verifies output and all inputs.
- Warm up each arm for 1/8 batch, then retain all eight NHR/RHN alternating
  paired trials per shape. H remains in the middle. Batch sizes are 2048
  calls for 4×1×8×32 and 64 for 8×2×32×64. Require successful exit and all
  16 CSV records; `PASS` concerns correctness only. Report total wall ns
  divided by iterations for per-call values. Treat any batch under 1 ms as
  inconclusive for that comparison; no filtering, retries or automatic win.

Source inspection only. No builds, timing, tests or CI queries by this agent;
physical execution and interpretation are with the integration owner.
