# Installed SDK: reduce squared residuals

Compute `sum_axis<1>((X - Y) * (X - Y))` over dense [B,R,H,D] fp32,
publish [B,H,D] once and keep an owning observation. This is a standalone
Linux x86-64 consumer. Four libraries differ only in their entry names and
explicit compilation choices; the compiler gets no workload identifier.

| Arm | `--optimization` | `--mapped-sum-input-order` |
| --- | --- | --- |
| S | fuse-map-sum | no |
| T | fuse-map-chain | no |
| U | fuse-map-chain | yes |
| V | fuse-map-sum | yes |
| C | checked Clang C++ with SDK types, no generated math | n/a |

S/V fold the square into the sum. T/U also remove the residual tensor.
U/T and V/S compare traversal at fixed requested fusion coverage. The reduction
still walks R in order for every output. T/S and U/V compare fusion at
fixed traversal. These are **whole call** comparisons, not timing just
the arithmetic or proving any particular memory traffic.

## Reproduce

[Build and install](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install)
a trusted [SDK](../../../docs/mdslc/REGION_SHARED_SDK_V1.md) from this
revision with experimental regions enabled and the default `bin`, `lib`,
`include` layout. Use Release scalar, no sanitizers or provider, coherent
Clang/LLVM/MLIR 21.1.8 with `/usr/bin/clang++-21` and GNU bfd. Keep the
relocated installation, compiler and host fixed. The client needs `/proc`,
`/usr/bin/taskset` and an x86-64 CPU exposing both FTZ and DAZ in
`MXCSR_MASK` for the hostile floating-point environment checks. Use Python 3.11+ and choose an
allowed, otherwise idle logical CPU. Record the exact Git revision,
SDK identity and machine separately. For example, from this directory:

```sh
SDK="/path/to/installed sdk"
CPU=10
sha256sum "$SDK/bin/mdslc-region"
# Check against the independently recorded installation digest.
PIN="replace-with-that-digest"
python3 -IB run.py --sdk "$SDK" --driver-sha256 "$PIN" --cpu "$CPU" --out "/path/to/new check"
```

Choose a fresh leaf under an existing, private parent outside the
repository and SDK; avoid `:`, `;`, `$`, `|` and control characters.
The launcher runs with a small environment, no inherited loader overrides.
Inspect `log.jsonl` (commands, stdout, stderr), `check.txt`, `report.json`
(digests, loaded paths), and the adjacent private compiler receipts.
The scripts check stage hashes and required schedule changes, real entry
owners, runtime identity and caller CPUs. Use the original compilation
to issue code, never saved inspection IR. These checks detect drift in
a trusted environment; they do not authenticate an unknown SDK. The client
sets a 50-second alarm per process; a timeout (SIGALRM) invalidates that run.

Checking exercises both shapes with shifted aliases into either input,
competing short inputs, mismatched reduction extents, short and read-only
outputs, first failure, unchanged data, and observation after overwrite.
Additional controls include empty shapes, ordered accumulation, strict
rounding, tiny products and separate multiply/add. C checks equivalent
outcomes **for this corpus**. It has its own storage and FP guards: two FP
scopes rather than three, different x87 and restore checks, and different
allocation obligations. C materializes the full squared tensor and then
reduces it in input order. The client and C use Clang `-O3`; the installed
issuer uses `-O2 -fPIC` for generated math. Neither permits FMA contraction.
This compares deployed recipes, not equal flags or the same algorithm.
For example, an out-of-corpus simultaneous output
shape and capacity error need not have the same precedence. This is not
a drop-in replacement or a fully matched runtime contract.

For exploratory timing run the same command with another fresh output
and `--measure`. Only after the untimed check, a new single-CPU process
checks controls, warms each variant, runs ten balanced orders (32,768 calls
per arm per order on 2×3×4×17, 128 on 2×95×8×67), and rechecks. Only
successful disjoint calls with reused input data are timed. Timed work
includes status checks, destruction of each result and taking the last
observation. Final comparison, destination clobber and retained observation
destruction are outside the batch. `measure.txt` includes the warmups (trial
zero), raw and monotonic wall times, thread CPU time, CPUs and checksums.

The printed medians summarize the current process, excluding trial zero.
They are not an independent replay or a second Python numerical oracle. They do **not** qualify a
speedup. Record contention, allocator, frequency and processor conditions,
check all raw samples and use a prespecified paired analysis before drawing
performance conclusions. No cache flushing, process isolation beyond a
new consumer, or system-wide scheduling control is provided.
