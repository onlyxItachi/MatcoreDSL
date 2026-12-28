# Warm tool inputs: full reread component, 17 December 2026 UTC

**Not a compiler speedup.** On this machine, comparing reread bytes to a
private initial image added first-pass time and retained about 58 MiB, but
took less time than repeating LLVM SHA-256 over six passes. Measure a
complete installed compilation before deciding. The [driver profile](profile-diagnostics-20261217.md)
does not say how much time is attributable to these two files.

## Component boundary

Clang 21, C++20 -O3, Linux x86-64, CPU 10, nice 10, performance governor,
sibling 22 not reserved. Warm file inputs: configured clang++ and clang-cpp
(137,584 and 60,307,904 bytes) from the map-sum study. This is a stand-alone
C++ model, not issuer code. Three fresh processes per block. Orders LME MEL
ELM EML MLE LEM, then those six rows in reverse. Each process first checks
both files against the pinned digests. All arms reopen and read every byte
every pass with file identity and timestamp checks. No metadata shortcut.

- L: LLVM SHA-256 each time.
- M: also allocate and fill a detached copy on pass one; compare against
  that copy on each of the other five passes. Verification of the retained
  bytes and copy destruction are outside the clocks.
- E: OpenSSL EVP SHA-256 each pass including context setup and teardown.
  This is a comparator, not a new product dependency.

All 216 intervals cleared the clock checks: positive, raw vs monotonic
difference at most 1% + 2 µs, thread CPU in [0.9 × raw, raw + 2 µs].
Primary: sum of six monotonic-raw durations within the child; no startup,
warmup, sampling of memory, logging or postvalidation. No extrapolation.
M kept 60,445,488 bytes. Anonymous RSS deltas (KiB) L/M/E: 8/59,040/8,
approximate process observations, not allocation counts.

## All 36 children

Total milliseconds per process for the indicated passes (min/median/max).

Interval | L | M | E
--- | --- | --- | ---
all wall | 934.557/938.704/956.646 | 201.378/202.691/210.714 | 253.117/256.024/266.650
first wall | 155.383/156.315/157.985 | 169.628/170.560/172.251 | 42.026/42.595/43.446
next five wall | 777.542/781.946/800.187 | 31.469/31.974/39.876 | 210.812/213.048/223.444
all CPU | 934.497/938.536/956.248 | 201.363/202.652/210.673 | 253.112/255.961/266.414
first CPU | 155.367/156.295/157.970 | 169.627/170.507/172.229 | 42.024/42.561/43.444
next five CPU | 777.455/781.681/799.801 | 31.460/31.957/39.871 | 210.808/213.024/223.210

Within-block duration ratios in block order. Final column: min/median/max.
All are descriptive; no direction or significance gate.

Interval | Ratio | Twelve pairs | Summary
--- | --- | --- | ---
all wall | M/L | 0.217450 0.222998 0.216936 0.223878 0.215211 0.223955 0.215241 0.211781 0.215424 0.214024 0.215120 0.220432 | 0.211781/0.216180/0.223955
all wall | E/L | 0.270842 0.272045 0.285260 0.270257 0.274496 0.277699 0.274236 0.273438 0.275907 0.268284 0.272301 0.269747 | 0.268284/0.272870/0.285260
first wall | M/L | 1.101061 1.092894 1.089365 1.096802 1.089358 1.101008 1.081515 1.090629 1.082145 1.079179 1.089087 1.095959 | 1.079179/1.089997/1.101061
first wall | E/L | 0.271260 0.271950 0.274816 0.273195 0.278609 0.273596 0.272141 0.275480 0.274701 0.266036 0.272454 0.271008 | 0.266036/0.272825/0.278609
next five wall | M/L | 0.041016 0.049420 0.040530 0.050864 0.040638 0.049033 0.041526 0.039941 0.040268 0.040591 0.040339 0.045627 | 0.039941/0.040827/0.050864
next five wall | E/L | 0.270758 0.272064 0.287372 0.269675 0.273674 0.278517 0.274656 0.273039 0.276151 0.268735 0.272271 0.269495 | 0.268735/0.272655/0.287372
all CPU | M/L | 0.217420 0.222973 0.216949 0.223949 0.215271 0.223969 0.215281 0.211794 0.215476 0.213988 0.215159 0.220362 | 0.211794/0.216213/0.223969
all CPU | E/L | 0.270854 0.272066 0.285035 0.270352 0.274578 0.277661 0.274154 0.273444 0.275925 0.268359 0.272271 0.269781 | 0.268359/0.272858/0.285035
first CPU | M/L | 1.101006 1.092918 1.089367 1.096783 1.091508 1.101015 1.081604 1.090528 1.082186 1.078860 1.089122 1.095498 | 1.078860/1.091018/1.101015
first CPU | E/L | 0.271266 0.271961 0.274808 0.273157 0.279186 0.273554 0.272154 0.275490 0.274643 0.266098 0.271996 0.271028 | 0.266098/0.272655/0.279186
next five CPU | M/L | 0.040992 0.049376 0.040529 0.050883 0.040635 0.049024 0.041531 0.039907 0.040261 0.040600 0.040345 0.045629 | 0.039907/0.040813/0.050883
next five CPU | E/L | 0.270772 0.272086 0.287103 0.269796 0.273659 0.278480 0.274555 0.273044 0.276184 0.268812 0.272326 0.269532 | 0.268812/0.272685/0.287103

## Historical evidence

Operator-local `benchmark_reports/alpha-advancement-20261217/recheck-model/`:
see PLAN.md, model.cpp, run.py and sibling host-profiles/recheck-model.
The Dec 28 recheck matched all 26 preparation and 145 raw saved file
digests and independently reconstructed the clock arithmetic. The installed
libc has since changed. No claim of a successful fresh replay or of any
particular pass count inside an actual compiler invocation.

SHA-256:

- PLAN.md: `0f9f55d878b541f7b86dfe96cc4b85333251a90659d67ead087a2570fada6fec`
- model.cpp: `7bdc7885bdc1a41830d77a408b642caa331a0191f1ae85460753f29e4cc4a2c9`
- prepared.json: `503f9e4743dbea8da5455043c0b04ca42a54f1cd24f8de7c3bcfa3d0670cd8d7`
- summary.json: `32bb436dda2720e3fcd4769a30ecb893d01c7e120c0b8430ed8ab1ae700bf697`
