# Forced native CPU replay, 2026-12-17 local

**No qualified directional regression or improvement across revisions.**
That is not a preservation claim. Only packed AVX-512 at 256³ and
127×129×131 met the bounded stability criterion among 25 native B/A
comparisons. Of the rest, 21 failed spread and/or tail stability and two
passed stability but exceeded the ±10% band. None of the 25 had all eight
latency ratios beyond 5% in a single direction, even ignoring stability.

On 1×4096×4096 the current compiler-vectorized, unpacked variant gave
3.631–9.972 times the single-thread OpenBLAS throughput (paired median
5.767, historical two-pass estimate 5.637). **Inconclusive magnitude**:
both implementations were unstable. This is a forced GEMM kernel, not a
general GEMV speedup. 4096×4096×1 and ×8 are outer-product-like cases.
Of the current provider comparisons, only two decisions qualified, both
losses for packed AVX2 (256³ and 1024³). At both sizes packed AVX-512
had higher median throughput than packed AVX2 but did not qualify against
OpenBLAS. None of these measurements is a planner or parity result.

The minimum-median native variant changed from the [archive](cpu-performance-deep-audit-v1.md)
on 1024³ (2→5), 4096×64×4096 (5→2) and 4096×4096×8 (2→5).
The rebuild of A shares those three changes and also switches V→5
on 8×4096×4096, where B returns to V. These are ungraded rankings;
do not attribute them to the new kernels. Since M6, e778c64 added the AVX2
full-tile path, 89023a3 widened AVX-512, and e.g. 847eff8 changed
storage validation. The forced comparison does not isolate any one
change, cover parallel behavior, or measure strict generated f32 math.
The native FMA and provider contracts are not the generated-strict one.

## Design and receipts

On one Ryzen AI 9 HX 370, Linux x86-64, performance governor, boost on,
compact physical-core policy, persistent worker on CPU 0, caller on 23,
steady clock. One worker, not a one-thread process. Same seven resolved
shared dependencies including pthread OpenBLAS 0.3.32 (DYNAMIC_ARCH,
Cooperlake, SHA-256 be2e7d119279836105e0361be92c78dbcd8a6e7357e74339bdbb32a5195ee35e).
Release Clang 21.1.8 (6ubuntu1) -O3 -DNDEBUG. Complete hot implementation
call, workspace reused, including worker submission/sync, output stores
and transient packing where used. Not whole regions or application time.
Normal workstation background load; no other heavy project phases reported.
No sysadmin controls. A preliminary harness preflight rejected inherited
LD_LIBRARY_PATH before timings. Unset it for both arms.

- A: 509ef2b775e501783dfa7f2c4aa21e91f513bd6a; matcore-bench SHA-256
  1715bbfb90903b53d91beb489a63f23bc92d12dd883dc386f669f236e7d4e58e.
- B: b6536f3da71d417293d483bade8aa4d2df4395e4; SHA-256
  f985c8ea5a8cb2443400ff117331d5483e87c8b208e041626c269799a19fd188.
- Built only matcore-bench in separate clean checkouts with matching
  `-DMDSLC_ENABLE_OPENBLAS=ON -DMDSLC_REQUIRE_OPENBLAS=ON`,
  `-DMDSLC_ENABLE_BOOTSTRAP_FRONTEND=ON -DBUILD_TESTING=OFF`.
  Same CLI, not identical preconditioning: A uses a single calibration
  probe; B can use the fastest of three when the first is below 16 ms.
  Compare the **benchmark plus implementation** revisions.

Take the 34 table rows in order and reversed alternately. At each row
use consecutive processes, revision order AB,BA,BA,AB,BA,AB,AB,BA over
eight passes. V=cpu.compiler-vectorized.avx2-fma.f32.v1,
2=cpu.native-packed.avx2-fma.f32.v1,
5=cpu.native-packed.avx512-fma.f32.v1, O=cpu.external.openblas.f32.v1.
Intersection with the historical passing one-worker complete-hot rows;
no V in the archive at 1024³ or 4096×64×4096. Per process:

```sh
env -u LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$build/bin/matcore-bench" --m "$M" --n "$N" --k "$K" --variant "$variant" \
  --threads 1 --warmup 2 --iterations 7 --lhs-sequence 1 --timer-floor-us 1000 \
  --max-memory-mib 2048 --seed 5566823262476977457 --alignment 64 --guard \
  --json-out "$fresh_report" --reuse-workspace --include-packing --hot-cache \
  --physical-cores-only --affinity compact
```

544/544 reports, 3,808 measured aggregates, 52,325 timed calls, same
count of separate after-timing validation executions. Smallest aggregate
1.382 ms. 192 full-double reports (127×129×131, 256³, 1×4096×4096);
352 sampled-double (64 indices) plus whole-output finite/checksum scans.
No discards. Local ignored evidence:
`benchmark_reports/alpha-advancement-20261217/native`, PLAN.md SHA-256
3ea42714dc13a1c5e6e8373f1e512bc1cc776f74664409111512bdc4f355fff7;
sorted sha256sum list of 1,090 raw-clean files (relative paths including
raw-clean/) SHA-256 ac53b9388d1a099f416f1f94e3891039f373eabb0403e10ef8816d2b8a11adbc.
Independent read/recomputation matched all rows. SHA-256 of read_stdout.txt
636c835c06b0eaecea37ff4b1428ccf0b525d4266d74d853e9020a4f363feae5.
This diagnostic deliberately uses M6's 2/7, not #15's broader protocol.

## Which parts of the old path actually survived?

The 417-byte compiler-vectorized V leaf has identical relocatable
symbol bytes (SHA-256 `b19a6b897b43a4d19c695358cb473771556d3b7de0babb834aed10a00f66e0e8`).
So do the v1 plan and execute functions. The AVX-512 checked 4×16 leaf
also matches (745 bytes, `9bcb8e5facd0636153d3834f03184650ce894dd72455d209d2a6bc648591f1bb`).
To reproduce on these exact Clang objects, use `llvm-nm-21 -SC` and
`llvm-readelf-21 -SW`, then hash the symbol's file slice, not the
entire section. In the two `planner_runner.cpp.o` files V starts at
0xf760/0xfc60; in `cpu_packed_avx512.cpp.o` 4×16 starts at 0x150/0x270.
Linked V and 4×16 differ in call displacements to memset and memcpy
respectively. This does not establish unchanged performance.

- V still includes forced v1 planning. Reusing workspace does not remove
  the per-invocation RunnerPlan copy. See `planner_runner.cpp:1064` and
  `benchmark.cpp:958` in B under `compiler/tools/matcore-bench/`.
- Serial packed AVX2 in B runs checked v1, **not** the parallel v2
  entry. The v1 full tile itself changed. AVX-512 can now route two
  adjacent full tiles to one 4×32 body. For 256³ this predicts 512 wide
  calls instead of 1,024 narrow calls, not a measured instruction count.
  See `cpu_packed_avx2.cpp:204,346` and `cpu_packed_avx512.cpp:190`
  in B under `compiler/lib/runtime/`. The provider adapter also changed.
- Each JSON reports one worker but two starts across separate contexts.
  On this exact single-shape setup let v be untimed validations checked
  (= 7 × aggregate repetitions). Subtract 12 validation submissions,
  two warmups and 2v from total submissions. The remainder covers probes
  plus aggregate calibration. A always probes once. For B, repetition
  count >1 implies three probes by threshold; otherwise the remainder
  itself counts probes. Across the 272 files per arm this accounts for
  27,776/24,549 timed invocations and 2,246/1,750 extra calibration calls.
  B used three probes in 220 cases (133 still used a single repetition).
  Inference by counter balance, not measured per-probe durations.

## All endpoints

Archive: ratio of two-pass mean seconds (O/native). A → B throughput:
median of per-process 2MNK/(median seconds) in GF/s. B/A is latency,
smaller favors B. A/O and B/O are median paired throughput ratios
(larger favors native) in the same pass, not necessarily adjacent.
Reps = aggregate repetitions range. Spread = max/min process medians;
tail = worst p95/median (p95 is max here). Predeclared descriptive rule:
both arms spread ≤1.25 and tail ≤1.50; all eight ratios ≥1.05 or ≤0.95
to qualify direction (L = lower). Otherwise only B/A within [0.9,1.1]
in every pass with both stability gates is marked B (bounded). Unmarked
comparisons are inconclusive; O/O is not a comparison.

|M×N×K|Arm|Archive / O|A → B GF/s|B/A latency min · median · max|A/O → B/O|A/B reps|A/B spread|A/B tail|
|---|---|---:|---:|---|---|---|---|---|
|1024×1024×1024|O|—|148.66 → 146.34|0.922 · 1.011 · 1.078 B|—|1/1|1.13/1.10|1.13/1.26|
|1024×1024×1024|2|0.892|129.67 → 125.05|0.863 · 1.001 · 1.070|0.874 → 0.869 L|1/1|1.29/1.16|1.17/1.33|
|1024×1024×1024|5|0.878|134.32 → 141.97|0.861 · 0.932 · 0.993|0.907 → 0.979|1/1|1.14/1.06|1.36/1.80|
|256×256×256|V|0.447|65.39 → 65.56|0.917 · 0.999 · 1.016|0.440 → 0.441|8–12/8|1.10/1.02|2.04/1.67|
|256×256×256|O|—|148.82 → 148.67|0.994 · 1.004 · 1.011 B|—|18/18–20|1.01/1.02|1.04/1.14|
|256×256×256|2|0.876|130.07 → 126.32|1.010 · 1.033 · 1.050|0.872 → 0.847 L|12–28/16|1.03/1.03|1.69/1.38|
|256×256×256|5|0.902|131.61 → 141.40|0.906 · 0.932 · 0.957 B|0.887 L → 0.951|16–32/18–24|1.04/1.02|1.09/1.11|
|512×512×512|V|0.414|62.85 → 61.47|0.875 · 1.011 · 1.280|0.423 → 0.422|1/1|1.19/1.30|1.70/1.76|
|512×512×512|O|—|148.85 → 142.77|0.951 · 1.017 · 1.124|—|1–4/4|1.13/1.18|1.87/1.22|
|512×512×512|2|0.886|133.73 → 130.48|0.941 · 1.011 · 1.115|0.886 → 0.916|1–4/1–4|1.15/1.11|3.04/1.43|
|512×512×512|5|0.893|134.68 → 134.30|0.843 · 0.950 · 1.088|0.894 → 0.938|1–4/4|1.15/1.14|1.55/1.29|
|127×129×131|V|0.320|36.82 → 36.42|0.946 · 1.015 · 1.117|0.318 L → 0.315|34–64/32–36|1.07/1.11|1.04/1.06|
|127×129×131|O|—|116.12 → 115.48|0.943 · 1.003 · 1.018|—|110–188/106–112|1.08/1.02|1.21/1.65|
|127×129×131|2|0.833|96.05 → 91.56|0.991 · 1.053 · 1.105|0.828 → 0.789|92–176/86–90|1.07/1.06|1.73/1.11|
|127×129×131|5|0.843|98.13 → 101.78|0.947 · 0.966 · 0.989 B|0.848 L → 0.883|92–180/96–168|1.02/1.03|1.07/1.03|
|4096×64×4096|O|—|114.37 → 111.93|0.869 · 1.042 · 1.170|—|1/1|1.17/1.18|1.20/1.17|
|4096×64×4096|2|0.712|91.73 → 93.06|0.818 · 0.979 · 1.330|0.780 L → 0.801|1/1|1.24/1.39|1.19/1.26|
|4096×64×4096|5|0.749|84.82 → 88.61|0.779 · 0.952 · 1.044|0.762 L → 0.830|1/1|1.19/1.25|1.16/1.23|
|1×4096×4096|V|5.637|20.59 → 20.91|0.547 · 1.027 · 1.418|5.308 → 5.767|1–4/1–4|2.18/1.80|1.63/1.83|
|1×4096×4096|O|—|3.94 → 3.80|0.631 · 0.991 · 1.919|—|1/1|1.98/1.98|2.21/2.38|
|1×4096×4096|2|0.711|3.22 → 2.28|0.639 · 1.323 · 2.279|0.857 → 0.559|1/1|2.35/1.76|2.06/1.35|
|1×4096×4096|5|0.830|2.67 → 2.36|0.556 · 1.133 · 1.548|0.677 → 0.613|1/1|1.92/1.45|2.20/1.53|
|4096×4096×1|V|1.640|4.69 → 5.66|0.683 · 0.961 · 1.821|1.406 → 1.536|1/1|1.76/1.72|1.88/1.43|
|4096×4096×1|O|—|3.73 → 3.50|0.545 · 0.996 · 1.326|—|1/1|1.82/1.40|1.66/1.76|
|4096×4096×1|2|1.916|6.27 → 6.18|0.525 · 1.009 · 1.498|1.858 → 1.637|1/1|1.93/1.76|1.68/1.82|
|4096×4096×1|5|1.937|6.86 → 7.14|0.526 · 1.066 · 1.207|1.796 → 1.920|1/1|2.05/1.47|1.83/1.70|
|4096×4096×8|V|0.972|30.87 → 30.65|0.802 · 0.990 · 1.177|0.982 → 1.008|1/1|1.28/1.23|1.37/1.51|
|4096×4096×8|O|—|29.57 → 29.03|0.496 · 0.968 · 1.342|—|1/1|2.08/1.58|1.63/1.69|
|4096×4096×8|2|1.869|52.52 → 50.94|0.569 · 0.951 · 1.348|1.733 → 1.743|1/1|2.13/1.91|1.83/1.86|
|4096×4096×8|5|1.859|53.57 → 59.71|0.576 · 0.877 · 1.567|1.998 → 1.872|1/1|1.81/1.54|2.09/1.72|
|8×4096×4096|V|0.815|18.03 → 23.58|0.602 · 0.900 · 1.224|0.631 → 0.778|1/1|2.01/1.79|1.77/1.48|
|8×4096×4096|O|—|29.47 → 30.74|0.837 · 1.019 · 1.322|—|1/1|1.20/1.39|1.92/2.09|
|8×4096×4096|2|0.743|19.53 → 18.69|0.708 · 1.009 · 1.733|0.641 → 0.597|1/1|1.70/1.50|1.87/1.79|
|8×4096×4096|5|0.700|20.58 → 17.58|0.768 · 0.996 · 1.623|0.663 → 0.633|1/1|1.82/1.67|1.63/1.61|

## Later executable identity check (28 December UTC)

This is a static control, **not** a rerun of A/B. Compare B above with the
retained OpenBLAS-enabled Release build at the head of #169
(`87333df71fb387720ec2408c93920175c2d97b96`,
`matcore-bench` SHA-256 `a1fceb9c3a6037cbe3ecf42e1910aa9492c2500ebf9d72e96bccb62fc675e4a4`).
Their recorded Ninja link commands agree. The backend, v3 planner and
platform archives are byte-identical. The enclosing benchmark archive
is **not**. In the two executables, `cmp -l` found precisely 57 differing
bytes, all inside the GNU build ID and the embedded 40-byte source commit
(one-based offsets 921–940 and 387575–387614). Both `.text` sections hash
to `74faa686610dd894ac49d798b124216e4b7a9452b7a6e36cb65e82798e35e5ee`.

Recheck the retained pair with `readelf -SW`, `strings -td` and `cmp -l`.
Extract each text section using the recorded file offset 0x4650 and length
0x58756 (`dd if=bin/matcore-bench bs=1 skip=18000 count=362326 status=none | sha256sum`).
The union of repository paths from B's Ninja dependency log and
`ninja -t inputs matcore-bench` (41 files, including headers) also has
identical Git blobs between B, #169's head and the #172 merge
`4d9645012a5f850bbd6b456e7bcb3df42ef01777`. This does not include
all build configuration or system inputs. It does not establish binary
identity on later merges, unchanged timings, OpenBLAS parity, or anything
about the generated-strict path. Local audit receipt
`native-identities-28.json` SHA-256
`4cebec142550657f4793e08750fad04e4454fd3113ee077bc79aace7150017ea`.
