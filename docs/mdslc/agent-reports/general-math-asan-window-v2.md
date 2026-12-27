# General math: finish the instrumented source-connected scope

On #173 head `ec685cf1e460e440d129e8c45847af6ec5df53e8`, [push
attempt 1](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/49939404197/job/153923202894)
ran 2026-12-17 00:16:41–02:31:57 UTC. GitHub annotated the job as over
its 2 h 15 min execution limit. The final group reached 71/72 at
02:29:01; `driver.mlir_native_installed_relocated` started and the job
was cancelled before a verdict. **Not a pass.** The prior 90-minute
window (run 49003625691) predated the general tensor group.

Give just the hosted ASan+UBSan job 180 minutes for the existing serial
tests and both schedule configurations. This is a ceiling, not a runtime
forecast. No changes to individual timeouts, sanitizer environment, test
counts, concurrency, scheduling flags or failure handling. It cannot
qualify #173 retroactively. A new head still needs its own full checks;
investigate any actual test failure separately.
