# Ordered input loans: independent controls

[Test](../../../compiler/tests/typed_math/borrow_inputs.py): set
`MDSLC_TEST_CXX=/usr/bin/clang++-21` and run with `python3 -B` and either
`--driver <mdslc-region>` or `--install-build <build>` (retirement test CLI).
Compare the executable without/with loans, and one ordinary C++ caller
against separately issued fused libraries without/with loans.

Weighted frames use rank-three inputs at f1/f2 through f3 (f4 fused).
The f5 matrix must stay immutable across the shifted write at f6; its
alias at f8 must see that write. Eager selection f12 borrows both tag
arms and only the first comparison operand. The vector gain at f13
survives to f15 (f16 fused). Check both declared schedules against real
checked calls, arguments and reachable shims. Exercise guard priority,
empty and overflow shapes, owned observations, bit-preserving selection,
ordered f32 folds and caller FP restoration. A separate scalar publication
counterexample has no eligible input; reject the explicit request.

Author checks: source review, Python syntax and whitespace only. No driver,
compiler, executable or sanitizer run here; integration must run these
tests. No claim about allocation counts, latency or untested ranks.
