# Weighted panel example: source handoff

Base `74a6ed92ca451f9f41083ef1718f45cb1abb4e4a`. The independent SDK
exercise supplied a six-case caller for `none` and chain fusion with
input-order traversal. The [tutorial](../../../compiler/examples/weighted_panel/README.md)
preserves its producer and declaration; no compiler, SDK or test harness
changes. The expanded caller checks exact source locations, ordered effects,
backing-array bits and observation ownership beyond caller buffer lifetime.
Two matched empty-output denials isolate the first failing publication.

Source checks only: `cmp` against both supplied files matched, and the
extracted tutorial commands parsed with `sh -n` and `bash -n`. No build,
execution or timing in this handoff. The integration owner should run both
library variants and the optional borrowing controls against the matching
install, comparing the eight-case output and manifests with the tutorial.
The six-case input is not a run of this revision.
