# Paired CTest clients: ASan scheduling pilot (#207)

One runner, one build, the same test programs and the same limits.
Keep row-contiguous validation, manifest retention, the in-place switch
to scalar and artifact rebuild in order. **Only after** that barrier,
partition the original anchored selection into two sequential CTest
runs. At the pilot base `ee363840` the selection is 98 tests:

- 60 serial, including the shared SDK client, recurrence and retirement
  suites and conditional AVX2 coverage. Ordinary test failures here must
  not suppress the second run.
- 38 clients in **one** two-worker CTest. At most one direct consumer and
  one relocated SDK consumer. Each has a private temporary root. Each
  installer writes the producer's shared `install_manifest.txt`. The
  [matrix test](../../../compiler/tests/typed_math/matrix.py) temporarily
  replaces an archive in its own installation. Do not share installations.
  [Resource locks](https://cmake.org/cmake/help/latest/prop_test/RESOURCE_LOCK.html)
  enforce exclusion inside this CTest, **not** between CTest processes.
  The two lanes need not execute counterparts simultaneously.

The [runner](../../../.github/scripts/ci_paired_clients.py) compares the
three real inventories before running, checks the audited names, producer
arguments, limits and locks, then requires fresh JUnit records for each
group and both return codes. An AVX2 skip is not a pass. Default developer
builds and all other CI configurations retain their original scheduling.
To roll back, revert the workflow and paired registration change together:
leave the scalar barrier intact, drop the CMake option and run the same
selector with one `ctest -j1 --no-tests=error --output-on-failure`.
Do not increase limits, omit a client or accept a partial run as recovery.

## Local experiment, not the hosted qualification

On the [old #187 ASan job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52405667107/job/162104875036),
the proposed groups totalled 1,715.69 s direct and 993.00 s installed.
At fixed durations **at most** the shorter lane could be hidden in an
8,293 s job. This is not a prediction.

Isolated Linux x86-64 Ryzen AI 9 HX 370, CPUs 2,3, nice 15, CTest 4.3.2.
One warm ASan+UBSan Clang/MLIR 21.1.8 Debug -O1 line-tables-only tree,
OpenBLAS off, scalar from the start. Local research revision
`8f32fb962a4bc181a5c815ae622e105606557882` includes later math work.
Its timings do **not** qualify the CI branch or exercise the switch.

With the sanitizer job environment and `MDSLC_CI_PAIR_TYPED_CLIENTS=ON`,
use a fresh temporary root per invocation. Measure elapsed time around
CTest, not the lock wait. A=1 worker, B=2 workers, AB then BA:

```sh
taskset -c 2,3 nice -n15 ctest --test-dir "$build" -j"$workers" -V \
  --no-tests=error --output-on-failure -L '^mdslc_ci_pair$' \
  -R '^driver\.typed_math_(matrix|map_pair)(_installed_relocated)?$'
```

| Seconds | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Elapsed | 111.57 | 86.45 | 86.07 | 111.31 |
| Child CPU | 111.63 | 114.42 | 113.55 | 111.41 |

Both orders cleared the preset >10% elapsed gain and <15% extra CPU
thresholds. Four executions per arm, eleven bundles with identical
`math.ll`, `math.o` and `region.control.ll` hashes across arms. Separate
driver identities before/after installation. Minimum sampled available
RAM 6,611 MiB, no swap shift. No inference about all 38 clients, timeouts
or compiler speed. The trial warrants hosted testing, not broader adoption.
