# Dense reindexing: runtime and independent oracle

Base `a8bd4a5`. Both operations reuse the checked general tensor slot and
allocate fresh private destinations, even for equal input/output shapes.
Neither is an in-place map. Shape failure precedes allocation and invocation.
An empty result still needs the source kit, checked shape, owned result and
FP guard, but does not invoke the leaf.

- `SwapAxes` (13) requires one rank 2–8 input and two distinct in-range axes.
  The runtime exchanges those extents without changing rank.
- `ReshapeLike` (14) requires two rank 1–8 tensors and no axes. The checked
  dense footprints must match; zero products match even if the positions of
  zero differ. The output adopts every RHS extent. The leaf receives RHS
  dimensions and a null RHS data pointer. This does not erase the original
  checked read that produced the witness.

The two existing `runtime.closed_host.general_*` adapter tests cover malformed
signatures, allocation faults, unavailable kit, rejected consumption, null RHS
data, and huge zero-footprint shapes. Their strong doubles test the adapter,
not the arithmetic.

The [independent program](../../../compiler/tests/typed_math/general_unseen_reindex.mdsl)
swaps nonadjacent rank-six axes, regroups the row-major sequence into a
matrix, regroups into rank four, then swaps another pair. The oracle uses
integer words and byte comparisons, including signed zero, distinct NaNs
(quiet and signaling), infinities and subnormals. It checks overlapping
publications, retained observations after overwriting host buffers, FP state,
and the following prefixes:

| Outcome | Failed frontier | Last effect | Publications / observations |
|---|---:|---:|---:|
| Completed at 12 | 0 | 11 | 2 / 2 |
| Wrong matrix count | 5 | 0 | 0 / 0 |
| Wrong rank-four count, including zero vs nonzero | 8 | 7 | 1 / 1 |
| Short final capacity | 10 | 7 | 1 / 1 |

Checked the oracle's index sequences against a separate coordinate permutation
in memory on both nonempty shapes (360 and 150 elements) and two empty shapes;
reviewed source sites and whitespace. No builds or execution of the fixture in
this scope. Expected stdout: `reindex oracle passed`. Actual generated code,
artifact and execution checks are assigned to the integration owner.
