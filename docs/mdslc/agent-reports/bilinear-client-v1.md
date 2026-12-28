# Standalone bilinear correctness client

Base `22327d811422d37ea6c2686f4bb7cbc34260f73f`. The
[copyable example](../../../compiler/examples/bilinear/README.md) uses
only public headers and newly issued shared libraries for the SDK paths.

Provenance: retained local `alpha-advancement-20261217/carry-gemv` sources.
Both producers, both headers, `checked.cpp` and `direct.cpp` compare
byte-for-byte with that snapshot. Adapted its `consumer.cpp` and the
column-order integer oracle from `run.py`; retained the three fixed
scores and hashes. Removed timing, batch loops, affinity and host setup.
Added eight-term order and non-contraction checks at GEMV and DOT, an
MXCSR capability guard, and live symbol-to-entry pointer checks.
No raw reports, private dependencies or performance results are included.

Local checks: `cmp` on the six retained files and normalized producer
pair, `bash -n`, ShellCheck, and Clang++ 21 C++20 `-fsyntax-only` with
`-Wall -Wextra -Werror` against `compiler/include` passed on both
producers and all three caller TUs. No SDK invocation, linking, physical
tests or suite run by this agent. Pending integration: run the documented
command on a copied directory with a matching installed scalar SDK;
expect 3 × 34 workload checks and 13 × 4 numerical/empty checks.
