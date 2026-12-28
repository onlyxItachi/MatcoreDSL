# DOT and transposed GEMV: checked callers and direct controls

**The larger gap is not solved by moving the accumulator.** For a physical
769×127 transposed GEMV the carried whole call cost 5.36× the bounded
checked C++ comparator. Isolate traversal across independent outputs
before changing arithmetic, dispatch or numerical profiles. Local data,
28 December 2026 UTC, distinct from the [two-stage graph](carry-gemv-20261228.md).
No pooling with earlier measurements or rescue of refused trials.

Research `d51baa81a324c35dc5de6ef97db63570fa047e2d`, installed Release SDK,
Clang/LLVM/MLIR 21.1.8 on Linux x86-64 Ryzen AI 9 HX 370. Pin CPU 10,
performance governor, single task, one thread in OpenBLAS, shared workstation
lock, not exclusive hardware. Warm repeated disjoint buffers, no cache flush.

- H: MLIR-native strict read/read, DOT (rank zero) or transposed GEMV
  A[K,N]ᵀ x[K], publish, observe and complete. P: same GEMV,
  `--optimization carry-reductions` at frontier 3. No carried DOT result.
- C: ordinary C++ with bounded checks, snapshots, FP scope, overwrite and
  owned observation around D. Comparable core obligations here, not all
  failures, diagnostics, allocation order, ABI or source authentication.
  H/P/C times include status, progress, object destruction and retention
  of the batch's last observation.
- D: direct idiomatic Clang C++, disjoint arithmetic only. GEMV zeroes
  then streams contiguous rows; DOT one ordered +0 accumulator. C and D
  separately compiled C++20 -O3 -march=x86-64 -fno-fast-math
  -ffp-contract=off -fno-lto. Compiler issuer flags can differ.
- B: direct pthread OpenBLAS 0.3.32, sdot or row-major transpose sgemv
  (alpha=1, beta=0, unit increments). Neither D nor B pays the caller's
  ownership and observation costs. B is not an MDSLC route or a strict
  order implementation. Comparisons characterize costs, not replacements.

## Measurement

Reset uint32 seed 20261228 per shape. Fill A then x with
`s = 1664525*s + 1013904223` modulo 2³², then
`(2*(s>>29)-7)/32`. Odd K and 49K < 2²⁴ keep every partial sum exact
and results nonzero. Check final batch outputs bitwise with ordered
rounded reference and independent integer sums/digests, inputs/sentinels,
and snapshots after overwrite. No per-repeat content check. Untimed H/P/C
overlap and refusal prefixes. Untimed strict arithmetic probes including
cancellation, zero, tiny and separate rounding used N=1; timed exact inputs
cannot detect all ordering changes. No such strict claim for B.

DOT K:repeats 383:131072 and 131071:384. Then GEMV K×N 31×47:32768,
769×127:512 and 127×769:512. Warm HCDB / HPCDB with 1/8 batches.
Measured blocks: DOT HCBD CDHB DBCH BHDC BHDC DBCH CDHB HCBD; GEMV
HPBCD PCHDB CDPBH DBCHP BHDPC DCBPH BDHCP HBPDC PHCBD CPDHB.
Balanced positions and within-row predecessors, not independent samples.
Outside batches: setup, validation, hash, logging. All 237 rows retained.

| Cell | Arm | Median µs | Range µs | Spread |
|---|---|---:|---:|---:|
| dot-383 | H | 0.914174 | 0.910412–0.928454 | 1.0198 |
| dot-383 | C | 0.727102 | 0.721694–0.730216 | 1.0118 |
| dot-383 | D | 0.297482 | 0.296292–0.298996 | 1.0091 |
| dot-383 | B | 0.028764 | 0.028423–0.029036 | 1.0215 |
| dot-131071 | H | 290.456306 | 286.843893–302.186565 | 1.0535 |
| dot-131071 | C | 274.749000 | 272.577187–279.816854 | 1.0266 |
| dot-131071 | D | 120.520077 | 120.126859–120.958555 | 1.0069 |
| dot-131071 | B | 10.029438 | 9.872016–10.101570 | 1.0233 |
| trans-31x47 | H | 1.242127 | 1.236551–1.253807 | 1.0140 |
| trans-31x47 | P | 1.090106 | 1.086125–1.097759 | 1.0107 |
| trans-31x47 | C | 0.626304 | 0.620594–0.630446 | 1.0159 |
| trans-31x47 | D | 0.248242 | 0.246834–0.291651 | 1.1816 |
| trans-31x47 | B | 0.091176 | 0.089323–0.094470 | 1.0576 |
| trans-769x127 | H | 95.373479 | 95.184779–96.125463 | 1.0099 |
| trans-769x127 | P | 92.349991 | 91.981318–94.488430 | 1.0273 |
| trans-769x127 | C | 17.229215 | 16.976424–20.350234 | 1.1987 |
| trans-769x127 | D | 11.041777 | 10.963703–11.186359 | 1.0203 |
| trans-769x127 | B | 5.356354 | 4.898422–5.508773 | 1.1246 |
| trans-127x769 | H | 77.514137 | 77.203744–78.021207 | 1.0106 |
| trans-127x769 | P | 62.191554 | 62.061504–62.499494 | 1.0071 |
| trans-127x769 | C | 15.685239 | 15.531285–15.771109 | 1.0154 |
| trans-127x769 | D | 10.036748 | 9.932803–10.126299 | 1.0195 |
| trans-127x769 | B | 4.449068 | 3.914555–4.578617 | 1.1696 |

Primary by shape: DOT H/C, GEMV P/H. Other contrasts contextual.
Each raw monotonic batch ≥1 ms; thread CPU 90–101% (+2 µs upper slack);
both arms' raw spread ≤1.20; every paired ratio ≤0.95 or every one ≥1.05.
Integer decisions before rounding. No equivalence for inconclusive rows.

| Cell | Change | Median ratio | Min–max | Decision |
|---|---|---:|---:|---|
| dot-383 | H/C | 1.256324 | 1.24944–1.28320 | higher |
| dot-383 | H/D | 3.071344 | 3.05929–3.12274 | higher |
| dot-383 | H/B | 31.792527 | 31.52232–32.63182 | higher |
| dot-383 | C/D | 2.444935 | 2.41958–2.45694 | higher |
| dot-383 | C/B | 25.354188 | 24.85557–25.61137 | higher |
| dot-383 | D/B | 10.339124 | 10.27266–10.47474 | higher |
| dot-131071 | H/C | 1.061025 | 1.04025–1.07994 | inconclusive |
| dot-131071 | H/D | 2.415446 | 2.37596–2.49827 | higher |
| dot-131071 | H/B | 29.022932 | 28.67250–30.44060 | higher |
| dot-131071 | C/D | 2.281448 | 2.26306–2.31333 | higher |
| dot-131071 | C/B | 27.457649 | 27.16396–28.18720 | higher |
| dot-131071 | D/B | 12.031519 | 11.91835–12.18469 | higher |
| trans-31x47 | H/C | 1.990209 | 1.97203–2.00646 | higher |
| trans-31x47 | H/D | 4.986161 | 4.29900–5.06789 | higher |
| trans-31x47 | H/B | 13.573595 | 13.27206–13.95668 | higher |
| trans-31x47 | C/D | 2.509766 | 2.15508–2.54647 | higher |
| trans-31x47 | C/B | 6.836541 | 6.65325–7.05806 | higher |
| trans-31x47 | D/B | 2.736250 | 2.69217–3.08724 | higher |
| trans-31x47 | P/H | 0.877928 | 0.86841–0.88601 | lower |
| trans-31x47 | P/C | 1.748220 | 1.73232–1.76341 | higher |
| trans-31x47 | P/D | 4.389565 | 3.73328–4.43073 | higher |
| trans-31x47 | P/B | 11.948891 | 11.52555–12.23912 | higher |
| trans-769x127 | H/C | 5.536029 | 4.72356–5.60844 | higher |
| trans-769x127 | H/D | 8.638316 | 8.52141–8.71726 | higher |
| trans-769x127 | H/B | 17.822585 | 17.34068–19.43630 | higher |
| trans-769x127 | C/D | 1.554759 | 1.53861–1.84549 | higher |
| trans-769x127 | C/B | 3.206356 | 3.13300–3.84883 | higher |
| trans-769x127 | D/B | 2.073893 | 2.00526–2.23821 | higher |
| trans-769x127 | P/H | 0.968231 | 0.96567–0.98813 | inconclusive |
| trans-769x127 | P/C | 5.356549 | 4.57675–5.54187 | higher |
| trans-769x127 | P/D | 8.370287 | 8.23136–8.60106 | higher |
| trans-769x127 | P/B | 17.336654 | 16.79232–18.83485 | higher |
| trans-127x769 | H/C | 4.945189 | 4.89526–5.01862 | higher |
| trans-127x769 | H/D | 7.743371 | 7.63066–7.83082 | higher |
| trans-127x769 | H/B | 17.422776 | 16.98589–19.91174 | higher |
| trans-127x769 | C/D | 1.559484 | 1.53912–1.58204 | higher |
| trans-127x769 | C/B | 3.531548 | 3.40398–3.96757 | higher |
| trans-127x769 | D/B | 2.245985 | 2.18630–2.56919 | higher |
| trans-127x769 | P/H | 0.801708 | 0.79680–0.80954 | lower |
| trans-127x769 | P/C | 3.967204 | 3.95225–4.00695 | higher |
| trans-127x769 | P/D | 6.199301 | 6.13995–6.27613 | higher |
| trans-127x769 | P/B | 13.989384 | 13.57942–15.89786 | higher |

Generated H has strided K traversal, register feedback and repeated stores;
P unrolls by four with a final store. Direct GEMV has a versioned contiguous
inner traversal including packed mulps/addps. Code inspection alone does not
identify the bottleneck. The supervised process also incurred 1,404,371
minor faults and 0.741 s system time in aggregate, not attributable to
individual arms. No optimization default, parity or hardware-general claim.

## Local replay

Retained `benchmark_reports/alpha-advancement-20261217/oriented-vectors/`.
The harness checked binding, changed stages, actual loaded paths and
child accounting. Replay and independent reconstruction checked 23 arm
summaries, 42 contrasts, 396 pair ratios and five output digests. Use
the frozen trees, SDK and receipts; raw evidence is not distributed.

```sh
/usr/bin/python3 -IB run.py replay --revision d51baa81a324c35dc5de6ef97db63570fa047e2d --prepared 7f7193ac5258312bf3ce8f74728c34a1fdb9e3aaea401ee35f4319f88b64a43d
```

File | SHA-256
---|---
SDK receipt | `28359f09d1b4405d761570d04fb833d0777063d051809faa0162cf16dd2ba7d2`
PLAN.md | `dbb1b4af984a4c17e466225276b402844df5949450dbe10f50093631046446b1`
run.py | `8b28e844fe85f333d2b9cbd39c3788bcfbb6d7f89d05ce06911c0b5ec546330b`
audit.py | `b9dd6d1cf0d2c7923e42123e873bc3b87659ffe907838638b2c7effad56dae44`
consumer.cpp | `58b56b66cbccb612fba03c7504f966981eb16db77b361412c7e1fda731a2d438`
checked.cpp | `33af3530a595b263e1b09b5c2f91642e07fa23e445768393eafc13aa145f2f86`
direct.cpp | `ce283af5f8795c51faa072a311f0fd8c5d9f6dac0d41e55aa2b9964389cf0132`
prepared.json | `7f7193ac5258312bf3ce8f74728c34a1fdb9e3aaea401ee35f4319f88b64a43d`
raw.json | `f661fae21015afa85464a4c201750be86f88c63007ad03a5c52681d1c62ee890`
stdout.csv | `d1d9d9c885ac9399d50afa1228f414838a3d4718d1275cc3443b28a6305a4dab`
summary.json | `2cba332d2fe025d0bfa4b872be67fc895c1cd853f77635c6654cd7dfd91cda8a`
