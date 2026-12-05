# Forced native AVX2: independent preregistration review

Reviewed the integrated producer `460e7e5b5cabbf0e533b9d0a735a4e04d8705914`
against `ffb97fa96b069b213b375125cd9608c59151a8fb` and the admission
correction `239d0b26e510a8907d87a86d1b1a386eb198aebe`. No remaining
source-review blocker. This is not a build, test execution, physical-selection
receipt or timing result. I did not run a compiler or benchmark.

The first attempt (`0f9d11f`) macro-renamed the fixture's `main`, which
relies on the implicit return reserved for the actual C++ entry point. The
root reviewer rejected it. `5a5011d` (integrated as `306cfb9`) restored the
original unwrapped workload, timer and oracle. I compared the original files
to the reviewed head and hashed them:

| File | SHA-256 |
| --- | --- |
| `two_gemm.mdsl` (measured here) | `858d37621c5912f1dd059b00979f7039309da9447af19d1e6c66e29e43cf6fe1` |
| `measure.h` | `67f63138d35132aa602415943f2975a3a5d6a059a44c615d2abb1b53aa90598c` |
| `pure_pair.mdsl` (separate phase, not measured here) | `a2d17eb97ffe5f63d121203394d3d5397982984c2ccb8eff3a725ffd839095c5` |

At `460e7e5`, a clean alternate harness checkout could change the measured
workload/header and still pass runner admission: snapshotting arbitrary
starting hashes did not require the registered hashes. `239d0b2` checks
**both** original digests for preflight and timing before the physical probe
or source issuance. The regression covers a changed source, changed header
and swapped digests.

All four arms observe C, read C back, then read D and publish/observe E:
A/B are hybrid scalar/AVX2, C/D native scalar/AVX2. Optimization is none,
shims baseline. Recipe comparisons B/A and D/C change schedule **and** ISA;
C/A and D/B compare pipelines at fixed recipe. The preflight requires native
control/structured equality, stock/source LLVM and whole-object equality
within each recipe, the actual DSO owners, and the constructor's forced policy
in each benchmark ELF. A separate on-CPU report shell checks both actual
Session calls using its own source/private production DSO; it does not observe
each timed GEMM or show dynamic vector counts for the two measured shapes.

Each cell uses two complete four-sequence Williams blocks and eight ratios per
contrast. The original host has no nonce: the trusted recorder checks consecutive
launch order, argv/CPU, successful exit, and all six stdout records. That is not
authentication of an imported log. Keep all samples, the 1 ms aggregate floor,
1.20 raw spread cap and all-eight 5% directional threshold. Do not pool prior
receipts. No speed, isolated ISA effect, hardware coverage or default-policy
claim follows from reviewing these controls.
