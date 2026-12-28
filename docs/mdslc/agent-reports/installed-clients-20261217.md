# Fresh relocated SDK, five external clients

Exact compiler `7b5a6dca2ba9696c2519a489cece89823ea695b4` (not a release). Linux x86-64,
Clang/MLIR 21.1.8, production Release, scalar, no provider, tests,
instrumentation or accelerators. Fresh installed tree moved to a path
with spaces. SDK receipt SHA-256 `0a6a80a706a3059581ee4657295ee4320470f76ae55b17bed341cda942181482`.
Consumer outputs live outside the tree. Checked loader paths for each
issued library and runtime with `ldd`; no producer build path or missing
dependency. Rehashed all 893 recorded files across the five receipts.

Use the compiler, examples and shell commands at `7b5a6dca`, including its
[three-policy loop](https://github.com/onlyxItachi/MatcoreDSL/blob/7b5a6dca2ba9696c2519a489cece89823ea695b4/compiler/examples/row_distance/README.md).
Use the production Build steps in the [candidate procedure](general-math-candidate-replay.md),
not its revision pin. Move the **whole** prefix, export `sdk`, and run from
clean external directories. For ATen apply the procedure's installed-header
and absolute-driver substitutions. Links below track current examples, which
have since gained checks and policies unavailable in the measured compiler.

- [Guide](../WRITING_REGIONS.md) demo printed `score = -11.5`.
- [Row distance](../../../compiler/examples/row_distance/README.md): all
  three policies passed.
- [Filter bank](../../../compiler/examples/filter_bank/README.md): four
  policies × ten cases, plus ordered rounding and caller-environment checks.
- [Multiple TUs](../../../compiler/examples/multitu/README.md): direct CLI
  and CMake passed, CMake rebuild did no work. The first harness incorrectly
  expected a private pattern library among the loader dependencies. That
  harness failed after the clients ran. In a fresh directory required
  both `libchoose.so` and `liborient.so` from the right issue locations,
  the relocated runtime, **and absence** of a private adapter DSO.
- [ATen MSE](../../../compiler/examples/aten_mse/README.md): five comparisons,
  nine refusals. Pinned CPU 2.12.0 `7661cd9c6b841b62b7f411aa52ec51f05457263b`;
  verified version file and linked libtorch, libtorch_cpu and libc10
  against local wheel RECORD. Not dispatcher-wide coverage.

Local `verified.json` SHA-256 in the same order as above:

```text
350f7f5651fffcaadfac85d727ae19eb7425b2a41acd0faa71210fa9787c0c52  clients-guide/verified.json
947436d5a964f74347cf3f84ef5b9840758cf5da1848637f4dca43344d200bd7  clients-row_distance/verified.json
231f34ea83242195e949a6dcfe0bb39b6ebc7f232150bf04232f119e3a49f158  clients-filter_bank/verified.json
e1880a9a0c5e70f9383e1cdf8be21ef6b148df5025b6690917885f5c2b9b5033  clients-multitu-2/verified.json
b0abfd5ebf83635d498d4a0fbceb8dd8fa7a720e39265c499bcff2c6ed8c4d4a  clients-aten/verified.json
```

See also the [independent authoring controls](authoring-study-20261217.md).
These receipts do not count as tests on subsequent compiler revisions.
