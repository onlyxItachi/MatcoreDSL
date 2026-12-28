# Installed controls: integration check, 27 December 2026 UTC

Linux x86-64. Tested the controls at `f1a1878c456b4a02dcc8c592b7409f60774f1937`.
The following CI-only merge did not touch the example, skill or diagnostic.
The compiler was the separate #173 producer at `ec685cf1e460e440d129e8c45847af6ec5df53e8`
(Clang/LLVM/MLIR 21.1.8, production Release, scalar, no instrumentation,
provider or accelerator, relocated install). SDK receipt SHA-256
`7f4e6c1c29fecfea58cd811909c20ab8b3ab6a7eb5c29e0df10a80fc0e45d114`.

- [Row distance](../../../compiler/examples/row_distance/README.md): the shell
  block executed outside the tree. Six passes and six distinct requested
  realizations. A previous baseline directory containing the same library
  name was deliberately on the block's inherited `LD_LIBRARY_PATH`.
  The recipe now starts children with a clean environment and checks the
  two expected loader paths. Independent `ldd` and manifest checks also
  agreed; these are resolution checks, not in-process tracing.
- [Filter bank](../../../compiler/examples/filter_bank/README.md):
  `controls/check.sh` passed 92 checks, H/R/C/F plus two ordinary Clang
  controls, including the negative and alias cases. Matched oracle IDs
  `62ec0a92a38d086f`, `c370b0617575c1c3`. All four issuances exclude
  implicit retirement.
- [Packed diagnostic](../../../compiler/benchmarks/packed_storage/README.md):
  seven policies × two sizes. Initial harness wrongly assumed all arms
  have the same stage count. The corrected check requires the additional
  fused MLIR stage on just the fusion arm. Two fresh series agreed;
  independent interval replay of the last series matched 14/14 rows
  (830 tracked requests). This measures requested storage, not timing,
  cache traffic or RSS. No production allocator replacement.

Local rerun receipts (SHA-256, not shipped): `external-row-b/verified.json`
`6a34c6b062a80c87009b9867663aed2252b95e322814f410636b309cc7316d78`,
`filter-client-b/app` `759efe289209c8241b26fc2fb6b999967965dc22a422a4b61f7e8c63fc158707`,
`packed-check-D28-c/requests.json`
`ea81117c7de5e988f176b8f1e34fd646708c45977dc4b326ff1b25495f7dbb16`.
Use fresh output directories when repeating these checks. New paths and
installs need not reproduce artifact bytes.
