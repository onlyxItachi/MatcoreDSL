# External example: calibrated flicker

[calibrated_flicker.mdsl](../../../compiler/examples/experimental/calibrated_flicker.mdsl)
uses only the experimental public region API. Run its `pipeline` entry
with MLIR-native generated-strict and execute the resulting program.
Expected stdout: `PASS` and a newline.

For each signed spectral filter and pixel, compute the temporal population
variance P. Given quiet variances N, estimate relative noise drift
`d = (sum(min(P, 3.5 N)) - sum(N)) / (sum(N) + 0.25)`. Return d and
`sqrt(max(P - (N + N * (0.6 d)), 0))`. Clipping protects the global estimate,
not the measured signal. Inputs are finite, with positive calibrated variances.

The C++ reference visits one detector track at a time. A separate arithmetic
sanity check predicts 20/40 and 13/24 positive amplitudes for the changing
bursts, and zero for the one-frame control. The second run overwrites its
calibration buffer. Largest burst: 420 samples. No builds or SDK execution
in this assignment; these expectations are not observed compiler results.
