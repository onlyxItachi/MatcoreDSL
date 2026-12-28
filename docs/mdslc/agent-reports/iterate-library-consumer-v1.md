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
