# PR #143: native output schedules and private ABI shims

[PR #143](https://github.com/onlyxItachi/MatcoreDSL/pull/143) merged normally
on 2026-12-05 at 21:02:32 UTC. **26/26 hosted check runs succeeded**: 15
pull-request jobs and 11 push jobs. All eight workflow runs were attempt 1 and
reported the same head. These qualify the [bounded source/ABI increment](../MLIR_NATIVE_SCHEDULES_AND_SHIMS_V1.md),
not a speedup, new target, or native fusion.

| Object | Full Git identity |
| --- | --- |
| Previous canonical main / first parent | `078095d0132c0413a8425472167cf00015cb1f5a` |
| PR head / push checkout / second parent | `94e344a33be63898bd3df0d6421da84bb7214389` |
| Pull-request checkout (test merge) | `978d4a02a7ea85fe1bde56c04e78c45c04853efe` |
| Actual canonical merge | `54fafd8c049aea7e41827d9a2bb7d6795b53ac39` |
| Full tree, identical for head, test merge and actual merge | `d0a4a7b5056e856d357e1e9185408cceb2cf9864` |

The two merge **commits** differ but have the same ordered parents and tree.
The reported jobs tested the head and test-merge checkouts, not a checkout of
the later actual merge commit.

| Hosted workflow | Pull request | Push |
| --- | --- | --- |
| Linux MDSLC (nine jobs) | [47561539264](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561539264) | [47561535620](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561535620) |
| Windows x64 | [47561539230](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561539230) | [47561535638](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561535638) |
| Repository hygiene | [47561539351](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561539351) | [47561535621](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561535621) |
| Native AArch64 strict (three jobs) | [47561539285](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561539285) | — |
| Root legacy build/test | [47561539284](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561539284) | — |

## What actually executed

The six direct tests were `frontend.mlir_native_{proposal,faults}` and
`driver.mlir_native_{execution,schedules,shims,installed_relocated}`.
All six passed without skips in scalar Linux x64 Release with OpenBLAS both
off and required, and in both Debug ASan+UBSan jobs after the scalar rebuild:
[PR 6/6, 645.40 s](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561539264/job/145803700337)
and [push 6/6, 1003.02 s](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47561535620/job/145803688555).
These are execution and installed/relocated-source results. Scheduled sanitizer
evidence retains the matched hybrid object/instrumentation boundary; it does not
claim a new native raw-leaf fault injection.

Linux job logs below distinguish CTest totals from skips. All listed suites
had **zero failures**. All the reported skips were AVX-512 cases: the single
skip was packed AVX-512; nineteen comprise that case, thirteen strict AVX-512F
cases and five AVX-512F output-pattern cases. They are not execution passes.

| Linux scope | Main CTest total | Skipped (PR / push) | Direct six |
| --- | ---: | ---: | --- |
| Release scalar MLIR, OpenBLAS off | 368 | 19 / 0 | yes |
| Release scalar MLIR, OpenBLAS required | 367 | 0 / 0 | yes |
| Release row-contiguous MLIR | 358 | 0 / 19 | no |
| Release parameterized output-pattern MLIR | 356 | 19 / 0 | no |
| Release MLIR off, OpenBLAS off / required | 91 / 92 | 0 / 1 (off); 0 / 0 (required) | no |
| Plain Debug row-contiguous MLIR | 362 | 19 / 0 | no |
| Debug ASan+UBSan, main row-contiguous scope | 236 | 0 / 19 | yes, separate scalar 6/6 above |
| TSan runtime, MLIR off | 4 | 0 / 0 | no |

The three ARM jobs ran their existing native strict scalar, row-contiguous and
output-tiled suites (130/132/130 cases, respectively), plus 44 private peel
and four source peel cases per job, with no listed skips. Windows clang-cl
ran its own package/compiler/runtime scope with Matcore MLIR disabled.
Neither establishes B1 execution on those platforms. Root CI and tracked-file
hygiene are separate regression checks.

## Local results and performance boundary

At the exact PR head, the [focused local gate](https://github.com/onlyxItachi/MatcoreDSL/pull/143#issuecomment-7444331439)
passed 7/7 in 321.66 s. The [full local Release run and repair](https://github.com/onlyxItachi/MatcoreDSL/pull/143#issuecomment-7444794223)
were **361/364**, then **3/3** (280.54 s), not a single all-green full run.
Package tests 24/25 had been configured at stale `054b12e`; benchmark
runner test 118 expected the current head while historical installed copies
embedded `c50c095`. That stale record is sufficient to reject the runner
input; the test deleted its temporary manifest, so the first failing
predicate cannot be identified uniquely. The build was reconfigured and the
benchmark provenance refreshed at the same head; no source or assertion changed.
The nine related benchmark/runtime-support regressions subsequently passed.
The fresh hosted qualifications above are independent of that local repair.

The [independent review](mlir-native-shim-schedule-independent-review-v1.md)
and [timings](../../performance/cpu/mlir-native-schedules-shims-20261205.md)
refer to measured producer `c50c095`, not a retiming of #143. Shim timing
showed no directional separation on the small cell and was inconclusive on
the large cell; all five schedule contrasts were inconclusive on both cells.
No faster default follows. The earlier [P7](../../performance/cpu/source-pattern-p7-2026-12-03.md)
has its own qualified workload and producer. The separate local strict-pair
candidate `387b65c` and its measurements are outside this canonical record.
