# Iterate library consumer: source handoff

Base `ec79153fe08aae7164a1222d11d9ae70755aa84f`.
[Example and proposed commands](../../../compiler/examples/iterate_library/README.md).
Authored from public region documentation and headers, without compiler
implementation or fixture inspection. One named strict Newton step feeds
two dynamic sites. An alias overwrites the invariant's storage between
sites; the ordinary C++ caller checks bitwise results, an owning snapshot,
zero-trip reads and competing count/write failures.

Source review and Git whitespace checks only. No build, execution,
benchmark or SDK validation by this author. The base excludes iteration
from shared producers. The integration owner must qualify this combination
and run the recipe against the matching installed SDK before claiming support.

## Installed regression handoff

At base `892a34fb`, [iterate.py](../../../compiler/tests/typed_math/iterate.py)
now includes the unmodified example in `driver.typed_math_iterate_installed_relocated`.
The expected entry is `refine_reciprocal`. With state `%1` and invariant `%2`,
the step defines `%3 = %1 + %1`, `%4 = %2 * %1`, `%5 = %4 * %1` and yields `%3 + %5`.
Both frontiers 3 and 6 must select that recipe. The existing shared fixture
and this example use the same artifact, linked dispatch and loader checks.
Python syntax and Git whitespace checks only; execution remains with the
integration owner.
