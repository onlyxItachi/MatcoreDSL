# Strict pair M/K/N: independent untimed preflight

**The frozen old/new products support the registered comparison; no latency was
measured in this receipt.** Old producer `8af58bda4695914ec1e55222348a649843750216`
and new producer `7405e8f9165d513bd451aeb735f3f29b587af46b` were clean. The
new Release driver SHA-256 was
`f5db3649f2ae122be81fa010184c8b3fedfae5b4728840b42551abdc09068d93`.

The producer's affected Release log (`qualification-7405e8f-affected.log`,
SHA-256 `3f38dd72c24bf4337a95d6f11f6c98c03188e6dec53dcaadac743f8d8265e375`)
records 24/24 passed, zero skips, 464.52 s. This **includes** the ten
`generated_cpu_fused_pair.*` gates: stage, issuer/CLI, normal and ASan
execution/object checks, and three negative sanitizer reads. The remaining
gates include actual hybrid/native source, proposal and fault paths, relocated
installation, program mode and benchmark analysis. The full 368-test suite was
**not run** on this frozen producer. The final combined integration still
requires its own 370-test run; neither producer inherits the other's full pass.

I independently rehashed all 67 frozen files in
`preflight-pair-mkn-7405e8f/evidence.json` (SHA-256
`f5d25191a89085f5594eecb1d6d4f8c97c7bd348ec676cbbb89ab2017c514343`).
All 61 recorded commands returned zero; status was `PREFLIGHT_ONLY`, with no
timed launches, cells or samples. All four issuances used the same
`pure_pair.mdsl`, forced `generated-strict` and `strict-fused-pair`.

| Product | Producer / route | Owning math DSO (SHA-256 prefix) | Reached wrapper (normalized SHA-256 prefix) |
| --- | --- | --- | --- |
| A | old, hybrid | stock `d4bedc02f1fb` | `9db72522f832` |
| B | new, hybrid | stock `006bb19c24f4` | `ded93cde6c30` |
| C | old, native baseline shims | source-private `eb20d9a4abd1` | `9db72522f832` |
| D | new, native baseline shims | source-private `9a4aaaf2cdfd` | `ded93cde6c30` |

For each producer I compared the complete stock and source-private pair LLVM,
object and all six retained sidecars: each matched byte-for-byte. Across
producers the executable host `.text` matched within each route, Runtime and
pair kit matched, and the two native control LLVM files and executable region
graphs matched (three checked reads, one checked pair, eight branches).
Static ELF call/jump inspection followed each public source entry to its
checked pair import and each recorded owning DSO's export to the math wrapper.
Both old wrappers contain ten scalar multiply/add pairs and no packed ones.
Both new wrappers contain four packed multiply/add pairs across the two
contractions, plus two scalar pairs for tails; none contains FMA. These are
static instruction counts, not dynamic work or speed.

I did not run a compiler, test executable or timed workload in this review.
At preflight sign-off, timing was held because of unrelated GAFIME compilation;
it must also not overlap the local combined build. This is a matched-product
and affected-test result, not a quiet-host receipt, default-policy change,
isolated SIMD comparison or performance result.
