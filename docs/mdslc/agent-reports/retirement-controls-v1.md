# Success-edge retirement controls

Test-only contribution against `61f33f9`. Integration owns registration,
compilation and execution. **Not run here** (shared workstation reservation);
there are no passing, timing, or qualification claims in this report.
Run `python3 -B compiler/tests/typed_math/retirement.py --driver <mdslc-region>`
on the integrated scalar Linux x64 producer.

The new fixture uses overlapping input, bias, two publications to the same
prefix, and a shifted late read. It checks both selection arms, an otherwise
dead operation, dimensions used only at that late read, retained observations
after caller mutation, empty inputs, competing descriptor failures, and
allocation failures at f4, f7 and f16. On return the only full-size payloads
left must belong to observations; the next trial checks their destruction.

Predictions for the successful 257-by-3 run, **not measurements**:

| Request | Full-size allocations | Peak live |
| --- | ---: | ---: |
| default storage | 13 | 13 |
| retirement only | 13 | 6 |
| project-then-reuse with retirement | 10 | 6 |

Ordinary replacement new/delete track only 3,084-byte payloads during this
single-threaded case, including observations. At f13 the live set with
retirement is x, the first observation, late, z, twice and the new selection.
This is not RSS, all allocator traffic, a stable public trace or a speed test.
The combined route additionally removes the expansion and two fresh buffers.

The Python harness compares the hand-derived fixture expectations against the
hashed manifest prefix and follows success-block PHIs in lowered control LLVM.
It checks reachable ELF adapter edges into the private candidate, unchanged
fresh tensor LLVM, the combined projection and move signatures, and a fourth
build reusing the strict map/sum oracle (operands live through f18). It expects
hybrid, compile-only, optimized shims, tiling and duplicate requests to fail
without publishing output. No compiler, ABI or default changes are included.
