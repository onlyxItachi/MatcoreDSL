# Mapped sum input order — execution test handoff, 2026-12-28

Base: `0b0c1f3771383d0e8631b749200f440986b44b38`.
The [driver test](../../../compiler/tests/typed_math/mapped_input.py) reuses
the existing strict C++ oracles and artifact checks. It compares the same
five mapped sums with and without input order. Only the first- and
middle-axis terminal loops may change; the final-axis and full sums,
source, checked control, structured and fused stages must match.

Additional chains exercise two projected operands (with and without the
reduced dimension), scalar capture, mixed projection and scalar snapshots,
and retirement. The relocated SDK cases link ordinary callers to issued
libraries. Refusals include unsupported requests and legal fusions without
a non-final-axis sum; neither output nor a private bundle may survive.

Python syntax (`-IB`, AST only) and scoped diff checks passed. A static
selector check matched both new CTest names. The sanitizer gate now expects
92 tests, not a measured count. Configuration, execution, sanitizer and
relocation results belong to integration; none run here.
