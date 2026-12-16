# Authoring study: two new programs, one installed SDK

All six initial producer submissions worked. That is evidence of usability
inside this envelope, **not** evidence that one source of instructions
improves results, that the executions have optimal cost, or that all
mathematical programs work.

## Design and cases

The operator gave three fresh-context agents (same requested GPT-6.3 Astra
Ultra, one per condition) the same caller header, installed headers,
version, CLI help, diagnostic, tasks and constraints. H: this common
material. D: add the writing guide. S: add the same guide **and** the
repository skill text. No example checkout, compiler edits or private
harness for authors. The parent used the submitted compiler arguments
and ran the same external C++ oracle. Model choice and isolation are
operator records, not proven by binary receipts. This did not test
automatic skill discovery.

- **channel_drift:** rank-three input, lane offset, scalar gain. Project
  offsets onto the lane axis, subtract, scale, sum along time, publish
  and observe metrics once, then publish their ordered scalar sum.
  Validate lane agreement even at zero time. A late scalar failure must
  preserve the completed prefix. Two policies: none and project-broadcast.
- **signed_mix:** contract the trailing axes of two row-major matrices.
  Publish the result *before* reading the rank-zero offset; use that read
  and the immutable result's full sum for the final scalar publication.
  Overlap may make this read depend on the earlier write. Policy: none.

All nine issue/link/execute variants passed on first submission, 26 A
cases × 6 and 28 B × 3 = 240 region calls, not 240 distinct tasks. The
assert-enabled caller covers overlap, empty shapes and mismatch, strict
finite bits, cancellation, subnormals, selected FP restoration, owning
observations beyond Result lifetime, and ordered failure prefixes. Later
failure sites check adjacency and location presence, not exact coordinates.
A project-broadcast keeps check 3 and projects at 4. No extraneous source
effects observed. Other realizations were not compared.

All authors explained the invalid hybrid shared-library request. Both
help and the refusal gave strong cues. A guide example closely resembles
A. At this revision the guide omitted project-then-reuse despite the CLI
listing it. No timing, provenance of prior training or comparative model
claim. Within each task/policy the control and math LLVM and math object
hashes matched across agents; source-bound public libraries did not.

## Reproduction boundary

Linux x86-64, Clang/LLVM/MLIR 21.1.8, scalar Release production SDK
(no testing, sanitizers or OpenBLAS), MLIR-native generated-strict,
separate shared regions, SDK headers and matching Runtime.
Compiler revision `7b5a6dca2ba9696c2519a489cece89823ea695b4`. Independent review
checked 15 packet hashes, 546 final file digests and 459 stage bindings.
ELF dependencies were inspected; this was not a trace of the timed loader.

Local evidence (ignored): `benchmark_reports/alpha-advancement-20261217/authoring/`
has the prospective CONTRACT.md, api.h, consumer.cpp, packets.py, evaluate.py,
H1/D1/S1 source, answer.json commands and reports. To repeat as a **new**
experiment use a fresh directory, preserve those contracts, issue the
three argv from each answer under its own directories, link the same
ordinary caller and run with assertions enabled. Do not mix compiler
installs or overwrite a previous trial. Historical local identity anchors
(SHA-256, not signatures):

- SDK receipt: `0a6a80a706a3059581ee4657295ee4320470f76ae55b17bed341cda942181482`
- Input manifest: `b05e900ec91c98f22312518f15858ea0e78601dbca9656cda6725b0cb47dcde9`
- H1: `8641c8097af3926fef9aadac7adf15237c382a77fdded1c1df2818eed4a78895`
- D1: `4794a88cab9e49cec1e4a398c6d8768e5961b87b7a408714a52771e7d8a6546f`
- S1: `1a16a4d2ee15c49985a672ab61a088098c186afe80ac37a928f4d1cb42709336`
