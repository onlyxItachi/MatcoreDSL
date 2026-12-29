# Map-chain loan controls

The [driver test](../../../compiler/tests/typed_math/borrow_inputs.py) compares
the same fused source with owned and borrowed reads. The build-tree test uses
an executable; the relocated SDK test uses a separately linked caller with
mapped input order. Expected read:last-use pairs are `1:6,2:8,15:19,20:23`.

In [the fixture](../../../compiler/tests/typed_math/borrow_chain.mdsl), two
applications of `(X-Y)*Y` share a body but borrow opposite roots. Reads 3 and
4 stay owned for different reasons: a later use across an aliased publication
and a scalar-capturing run. The axis fold checks masks 2/0/0/2, including two
shape-only guards; the full fold uses one read in both slots. The caller
checks rounded results, overlapping writes, owned observations and the
failure prefix at 15, 16, 24 and 26. When the only run captures a scalar or
projects a broadcast, borrowing must fail without publishing artifacts.

Fixture authoring on `1584895d`: Python AST parse, Clang 21 C++20
`-fsyntax-only` of the combined producer and caller, and diff whitespace
checks passed. No driver, linked execution, CI or timing run in this task.
Integration must run both `driver.typed_math_borrow_inputs` variants.
