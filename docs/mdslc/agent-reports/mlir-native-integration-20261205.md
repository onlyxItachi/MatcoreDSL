# MLIR-native integration and measurement ledger — 2026-12-05

Status: **B1 and checked forwarding qualified and normally merged.** See
[final qualification](#final-qualification-and-canonical-checkpoints) below.
Earlier sections preserve the chronological in-progress snapshots and failures;
they are not current blockers. No latency improvement is established.

## Starting state and hosted integration

Canonical `main` was independently read at
`457148fbc7813fa3f89f9add203e96c4cbca3f27` (PR #135). The local canonical
checkout was clean. Pending PRs remained draft/open:

| PR | Frozen head | Existing qualification |
| --- | --- | --- |
| #136 | `dfd2773ac80df14bf8b1fc352740409e9b34608f` | Six successful workflows; native push run `47037493122` blocked |
| #137 | `c5efb5eb92d51510a3c795dad41c9b85404de1b3` | Eight successful workflows, 26 successful jobs |
| #138 | `1ead2ff3dd6554b2607985caa386132c5bb665c6` | Eight successful workflows, 26 successful jobs |
| #139 | `b427d799d76dd3b2c386670519e6151126d9c13b` | Seven successful workflows, 23 successful jobs, old base |

Independent CI review checked actual original merge-checkout parents/trees.
#139 is **not stacked** on the repairs: its CURRENT_STATE has three three-way
conflict blocks against #138. Its eventual reconciliation needs new review and
qualification. No downstream green result substitutes for #136's gate.

The original #136 job `144017254964` cancelled while provisioning LLVM; build
and tests never ran. On December 5 the normal cancel API first succeeded at
12:24:20 UTC. One job-only rerun was accepted (HTTP 201) at 12:25:01 UTC;
request ID `2948:9174B:AD4A4B2:F6B849B:6B14029D`. It returned to queued,
attempt 1, without a replacement job. Subsequent normal and force-cancel
requests returned HTTP 409, "Cannot cancel a workflow re-run that has not yet
queued." This is not execution evidence. No repeated rerun, force push, gate
waiver, or Support ticket was issued. GitHub's
[troubleshooting guidance](https://docs.github.com/en/actions/how-tos/troubleshoot-workflows#canceling-workflows)
describes this abnormal queued/no-jobs condition and possible Support recovery;
the actual scheduler root cause is unknown.

## Independent engineering branch

Branch `feat/mdslc-mlir-native-region-v1`,
[draft PR #140](https://github.com/onlyxItachi/MatcoreDSL/pull/140), is explicitly
based on #139's `b427d799`, not represented as canonical or repair-inclusive.
Worktree: `/home/hamza-usta/mdslc-work/mlir-native-v1/integration`.
Build: adjacent `build-release`; coherent LLVM/Clang/MLIR 21.1.8,
Release, OpenBLAS OFF, GPU construction issuer/vector-readiness ON,
physical NVVM/ROCDL OFF, stock scalar strict schedule. Serial tests and at most
two low-priority compilation jobs; no parallel physical benchmark lane.

The issuer and independent-review lanes used explicitly selected
`gpt-6.2-astra`, `ultra`, at most two active subagents. Root owned driver,
artifact and measurement integration. See [implementation contract](../MLIR_NATIVE_REGION_V1.md),
[issuer report](mlir-native-b1-issuer-v1.md), and
[independent review](mlir-native-b1-independent-v1.md).

## Validation receipts and failures

- Initial focused Release run: 3/3 passed (proposal 7.67 s, injected faults
  2.53 s, public source execution 44.51 s). A final test-only FP-fault assertion
  was tightened afterward, so that receipt alone does not qualify it.
- Subsequent full-suite run independently passed the final proposal/fault/
  source execution tests in 7.51/2.50/52.30 s. The run is still incomplete at
  this ledger checkpoint.
- The full run exposed six failures: installed consumer, two source-inaccessible
  package tests, benchmark CLI, deep-audit runner and parity runner. Four logs
  explicitly reject dirty configure/build provenance. The latter two runner
  failures are consistent with that shared guard but their temporary evidence
  was already retired by their harness; do not claim their cause as reproduced
  until clean reconfiguration/rebuild and rerun. Preserve the original failure
  log; never weaken provenance checks.
- Relocated SDK test committed as `c1b0f90da8d41254b029ee43ea3cdc999f6bc67d`:
  syntax/diff checks only so far. Execution pending.
- Benchmark analysis unit tests: 5/5 passed; these test interpretation logic,
  not compiler execution or performance.

## Performance protocol

The [protocol](../../../compiler/benchmarks/mlir_native/README.md) and independent
review preceded measurement. A/B/C baseline compares hybrid off/on and native
off with identical actual scalar leaf LLVM/object instructions. A later
four-cell comparison adds native forwarding, only after an observed opportunity.
All raw samples, ordering, correctness and identity failures are retained;
predeclared floor/spread checks can make results inconclusive. No measurements
have been recorded at this ledger checkpoint.

The structural candidate is one repeated publication/read snapshot: 32 bytes
for the small cell, 4,884 bytes for the larger cell, plus two allocation-attempt
sites on each successful call. These are source/runtime-derived mechanism
counts, not measured memory bandwidth, cycles or speedup. Owning observations,
publication, original descriptor checks and failure frontiers must remain.

## Remaining gates

Finish the serial regression; reconfigure/rebuild from a clean committed tree
and rerun provenance-sensitive failures; execute relocated SDK qualification;
obtain exact-head Debug/sanitizer/platform CI; run the controlled baseline,
one justified optimization and its independent counterexamples; preserve
negative measurements. Reconcile/requalify canonical integration when the
external gate recovers. Do not mark CURRENT_STATE as a new canonical engineering
checkpoint before an actual qualified merge.

## Subsequent local qualification and recovery (same day)

The first complete Release sweep finished in 1262.36 s: 353 passed, six failed,
no skipped tests. The failure log is retained as `build-release/test-all.log`.
After committing all edits at `b957499d136c5503d80cb3e1699e6257a5a9719d`,
clean reconfiguration and the five-step provenance rebuild completed. The
11-test rerun passed in 357.17 s: all six failures above, proposal/fault/source
native tests, actual relocated SDK execution/refusal, and analysis-unit tests.
This establishes the dirty-provenance explanation by rerun, without weakening
any guard. It is not a single all-tests sweep of future source changes.

The relocated SDK test passed in 11.95 s; native execution in 43.87 s,
proposal/fault in 7.27/2.64 s. Test source now preserves explicit CI ASan/UBSan
options and checks expected instrumentation in LLVM, the actual object and
reachable private DSO. Local results here are uninstrumented Release, not a
sanitized producer pass. The new four-test sanitizer gate is additive: run all
existing row-contiguous scopes first, retain that manifest, rebuild scalar, then
assert and execute all four B1 tests. Review caught and fixed the initial
schedule mismatch before this gate was pushed.

The matched baseline completed at that exact committed producer, with negative/
inconclusive results retained in the [performance report](../../performance/cpu/mlir-native-two-gemm-v1.md).
No speedup was inferred. The dependent forwarding implementation is a distinct
commit `6dbb8be2be1f0c250a2f90b860d1fb12143c8220`, awaiting its tests and timing.

Supported CI recovery did not alter any PR head or commit. Creating the first
alias ref `ci/replay-pr136-dfd2773-20261205` at the frozen head triggered only
hygiene (`47522803324`); it did not qualify native/Windows. Independent review
then verified the immediate-parent diff matches their path filters. A second
fresh ref `ci/replay-pr136-ff-20261205` was initialized/read back at existing
parent `08bdc6643a6506e6cdc4fcfedf96c8a5333e2b3c`, then normally fast-forwarded
once to the unchanged `dfd2773`. This triggered native run `47523012673`
(nine real new job IDs), Windows `47523012729`, and hygiene `47523012632`.
Only successful final-head execution may qualify the missing scope; the old
stuck run remains unresolved. No forced ref update or history rewrite occurred.

To free hosted capacity, only six superseded feature-branch runs at `2a865628`
and `1fd89f7` were cancelled: `47522285284`, `47522285346`, `47522281794`,
`47521426217`, `47521426155`, `47521368778`. Latest submitted `b957499` runs
and the #136 recovery were retained. Those cancellations are not passing checks.

The forwarding source at clean `c76ed96` built successfully (15 incremental
steps). All five focused tests passed in 120.36 s: proposal 8.87 s, actual fault
sweeps 6.80 s, source execution 85.66 s, relocated SDK 18.98 s, analysis unit
test 0.05 s. The fault receipt reports ordinary total/read allocation attempts
19/2 versus forwarded 17/0. The four-way timing receipt completed afterward;
all timing contrasts are inconclusive under its unchanged stability gate.

Root created `feat/mdslc-mlir-native-forwarding-v1` at that unchanged commit
in the same isolated worktree, preserving the remote B1 PR #140 head `b957499`
for independent review/integration. No ref/history was rewritten; the earlier
local feature ref is ahead of its remote and must not be mistaken for #140's
submitted head. The optimization will receive a dependent review checkpoint.

## Completed pre-reconciliation qualification and canonical repair integration

The final clean forwarding producer `92ff94dc425885e3fc825455f727bc03a871adba`
passed the complete local Release suite: **361/361, no skips**, 1457.08 s.
`build-release/test-final-all.log` SHA-256:
`f537db3c1db50c385a1ab54cee735aec47a7a02e1dfaae7e6c6adbf785fa4cf7`.
This includes the additional two-forwarded-read `C*C` case and all four actual
pipeline/optimization controls. It does not qualify subsequently merged source.

Independent raw-log review confirmed the native four-test sanitizer gate on
both push and PR checkouts: B1 `b957499` jobs `145683361612` / `145683374789`,
forwarding `92ff94d` jobs `145689609780` / `145689778932`. Each passed the old
row scopes 236/1/2/44/4 first, rebuilt scalar, and passed proposal, injected
faults, source execution and relocated-install tests without skips. PR merge
checkouts had the identical complete trees of their respective heads. Successful
hosted tests enforce allocation/forwarding assertions; the directly printed
19/2 versus 17/0 counts are separately retained in the local test log.

The #136 exact-head replay completed successfully: native `47523012673` (nine
jobs), Windows `47523012729`, hygiene `47523012632`. Independent review read all
eleven actual checkouts as `dfd2773`. Row job `145683293683` passed 357/357 with
zero skips and production build/install qualification. Scalar/vector job
`145683293717` passed its focused vector gate, then **341 passed plus 19
AVX-512 hardware skips** of 360 selected, and its production build. No other
fresh replay job had CTest skips. The original `47037493122` remains queued;
it was never relabelled successful. Final vector log SHA-256:
`e2ef2c846aa76d61247d644b9a009355c7fe21277725b29492e5203c098dcd0f`.

Normal, non-squash canonical merges, verified by parents and full trees:

| PR | Preserved reviewed head | Actual canonical merge |
| --- | --- | --- |
| #136 | `dfd2773ac80df14bf8b1fc352740409e9b34608f` | `a05ee5a7179610d85dae9d404e3b8a086c754508` |
| #137 | `c5efb5eb92d51510a3c795dad41c9b85404de1b3` | `15b1b86ee7861a7d1b6c766098fcae11f2029ef1` |
| #138 | `1ead2ff3dd6554b2607985caa386132c5bb665c6` | `4970bde07a210d79dd818bb5ce2d4aa72c3e59bc` |

#137 and #138 retained 26/26 successful hosted checks. Each refreshed test
merge and actual canonical merge equalled its frozen qualified source tree.
After the later canonical revision existed, redundant superseded main push
native/Windows runs `47529440765`, `47529440797`, `47529563194`, `47529563233`
were cancelled to release capacity. They are not passes; retained pre-merge
qualification and the current canonical/reconciliation runs are separate.

#139 reconciled its three operator-checkpoint conflicts in normal merge
`35e44ff241fe7e6861a7327e6b5324bedfebb9f3`. Independent review confirmed only
documentation/guidance differs from canonical and the December 3 owner decision
and history are unchanged. B1 normally incorporated it in
`1fb8238372290659139c25878e25761ce2e53bdc`; another independent review verified
both parents' changes and additive GPU/diagnostic/native sanitizer gates.
The forwarding branch now incorporates that B1 revision. All combined-source
local/hosted qualification remains pending at this record; neither PR #140 nor
#141 is yet canonical. Their base branches must be changed to `main` after
dependencies integrate and before their respective normal merges.

## Final qualification and canonical checkpoints

Clean reconciled forwarding source `e17c015a3e49c21844067488079352c5acacbc24`
reconfigured and rebuilt all 31 affected targets with the recorded coherent
21.1.8 Release tuple. Focused **10/10** tests passed in 159.39 s, followed by
the complete **362/362** in 1483.25 s, with zero skips/failures. This includes
the actual source/native/forwarded/installed paths and canonical diagnostic/GPU
issuer repairs, not physical GPU execution. The working tree stayed clean.

Local logs under the existing `build-release` directory:

- `test-reconciled-e17c015-all.log`, SHA-256
  `543660e3f5a021b03228a278e3a6a9314cf60cc77c5b9d8d0a1a95ddb8773fba`.
- `test-reconciled-e17c015-focused.log`, SHA-256
  `9b298c2db78bae20c9db3b0b4e1d494f810b54f77fbcc849f3fccb4e0c017f93`.

Final hosted qualification was independently audited from actual job IDs,
raw checkout logs and source trees; see the
[durable hosted record](mlir-native-hosted-qualification-20261205.md).

| PR | Frozen qualified head | Successful checks | Actual normal canonical merge |
| --- | --- | --- | --- |
| #139 | `35e44ff241fe7e6861a7327e6b5324bedfebb9f3` | 23/23 | `303309b082b37a7c049f8bdc4e9a42da884f7285` |
| #140 | `1fb8238372290659139c25878e25761ce2e53bdc` | 26/26 | `65b6d35770ad90c105b8502710cc27351093377d` |
| #141 | `e17c015a3e49c21844067488079352c5acacbc24` | 26/26 | `4b349ca636582e5cce81a1f163c199a576da1c0a` |

For each engineering PR, four scalar Linux x64 Release jobs actually ran the
five native rows (including the analysis-unit test, not a performance run).
Both assertion-enabled Debug+ASan/UBSan jobs ran the four native proposal,
fault, source execution and relocated SDK tests after all original row-schedule
and additive GPU/diagnostic scopes. Plain unsanitized Debug, Windows and ARM
were regression coverage, **not direct B1 execution**. Hosted AVX-512-dependent
skips remain explicit in the independent record; green jobs do not mean every
test ran. Physical GPU/ARM/Windows B1 qualification is not claimed.

#140 and #141 were explicitly retargeted to `main`. The older `gh pr edit`
failed on a deprecated GraphQL Projects field before mutation; readback and
supported REST base updates were used. GitHub retained their original synthetic
merge refs, with their original parents. We did not relabel those checkouts.
Independent full-tree/common-ancestor proof established that each new canonical
base was byte-identical to the old base and the normal merge would equal the
qualified head. Exact-head guarded normal merges were then verified against
their actual two parents, complete tree and remote main/PR state. No forced
update, admin bypass, squash or unqualified content was involved.

Superseded post-merge main native runs `47535747758` (old #139 merge) and
`47537903763` (old #140 merge) were cancelled after their successors existed.
They are not passing evidence; the exact-head pre-merge qualification above
and current canonical runs remain separate.

The baseline and four-way timing receipts remain at their original `b957499`
and `c76ed96` producers. Their gates and negative/inconclusive results were
not changed or pooled. Actual allocation-attempt removal is established;
**no latency speedup, faster default or BLAS-parity conclusion follows**.

The next bounded performance experiment is private ABI shim code generation,
not another operation/target campaign: actual binaries contain descriptor
copies and status-conversion calls in both hybrid and native routes. Some
copies are required by the by-value ABI; neither a removable-byte count nor
cycle cost is proved by disassembly. Restrict an experiment to explicitly
compiler-issued shim definitions, preserve original host/ABI/FP boundaries,
leaf and candidate DSO bytes, and predeclare an order-balanced comparison on
the same two cells. Do not globally strip attributes, optimize arbitrary named
functions, alter host macro semantics, inline across the isolated arithmetic
boundary, or change the scalar schedule in that comparison. No implementation
of this follow-up was started during the completed B1/forwarding experiment.

## Checkpoint follow-up: enclosing sanitizer job budget

The initial documentation-only #142 head
`d49fa45bcfc3e3aedd59eeb106cfadcab44bcc98` did **not** complete its full hosted
gate. Push sanitizer [job 145735917888](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47540008629/job/145735917888)
was cancelled at the enclosing 60-minute limit. GitHub's annotation states
`The job has exceeded the maximum execution time of 1h0m0s`. Its raw log
SHA-256 is `adb69ed913cb3c3e31c7c98638d903104562dc446ca9d9ba4005384f793b4bcb`.
All original groups completed (the 236 selection had 217 passes and 19
AVX-512 skips), followed by the scalar rebuild and the proposal/fault tests.
Native source execution had only run about 149 s when cancelled, below its
unchanged 600 s per-test limit; installed/relocated had not started.
Neither missing outcome is a pass, nor is a sanitizer defect established.

The same-tree [PR sanitizer job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47540014627/job/145735937294)
completed all four native cases: execution took 218.20 s and installed/relocated
39.66 s. The cancelled job's earlier 236 selection took 2238.30 s versus the
PR job's 1520.65 s. These are observed durations, not a diagnosis of physical
runner contention or proof that the interrupted case would have passed.

After independent review, #142 includes a focused enclosing ASan job allowance
change from 60 to 90 minutes, matching the existing Release/Debug budgets.
Every selector, assertion, per-test/subprocess timeout, sanitizer option and
two-job build/serial-test limit remains unchanged. This is a checkpoint plus
CI-budget correction, not documentation-only or a compiler/runtime change.
The revised head requires fresh complete push and PR qualification; the
cancelled attempt remains historical and grants no missing test credit. The
final exact-head receipt belongs on [PR #142](https://github.com/onlyxItachi/MatcoreDSL/pull/142).
