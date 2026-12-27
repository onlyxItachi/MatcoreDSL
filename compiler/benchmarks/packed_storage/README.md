# Inspect storage in an issued packed aggregation

This is an **untimed diagnostic** for the experimental Linux x86-64
[region SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install).
Use one uninstrumented scalar CPU-only Release install with the native frontend,
experimental regions, Clang/LLVM/MLIR 21.1.8 and libstdc++, no provider or GPU.
The host uses `/usr/bin/clang++-21`, `/usr/bin/ldd` and Python ≥3.11. Use a
trusted SDK, loader and workspace; do not run it on downloaded object files.

From the repository root, supply the *installed* driver digest from your
build receipt (not the build-tree driver or the hash of the receipt) and a
new output directory under an existing parent:

```sh
/usr/bin/python3 -IB compiler/benchmarks/packed_storage/run.py \
  --sdk "$sdk" --driver-sha256 "$driver_sha256" --out "$work/packed"
```

The script splits the pinned [worked example](../../examples/experimental/attention_residuals.mdsl)
at its host boundary. Every arm uses the same producer, symbol and ordinary
C++ objects, but runs in its **own process** with only its own issued library.
It checks policy sites, the additional fused stage when applicable, issued
hashes and loader paths, and that retirement changes control but not the
arithmetic object. The manifests are receipts, never compiler input.

1. Run the original example's numerical, overlap and failure cases without
   instrumentation.
2. With a separate allocation probe, use ones for history and gain, zero
   query, and 4×1×8×32 then 8×2×32×64. The uniform weights are exact in
   these cases. Warm up once per shape. Check completion, publication and
   observation counts, output bits and retained bits after overwriting output.
3. Record the calling thread's ordinary C++ scalar and array allocation
   requests through result destruction, including bookkeeping. Replay each
   requested byte interval to verify the peak and bytes retained on return.
   An unmatched release, allocation during post-call inspection, leak or
   exhaustion of the fixed 512-request table fails the probe.

`requests.json` contains per-arm summaries and identities. `log.jsonl`
includes commands, diagnostics and the probe's ordered event intervals
(`acquire_tick:release_tick:requested_bytes`). Compare `none` and
`project-then-reuse` with and without retirement separately. Releasing
earlier can reduce peak live bytes without reducing allocation count.
A request matching the input size is **not** proof of what was allocated.

This diagnostic deliberately replaces ordinary unaligned `new`/`delete`
in the probe only. It does not cover aligned requests, C allocators, other
threads, allocator overhead or physical pages. It is not a guarantee of
interposition across platforms, a production interposition contract, an
RSS or timing measurement, or a rule for choosing an optimization.
