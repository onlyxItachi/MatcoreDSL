# Score a bank of filters from ordinary C++

This is a small external consumer of the [experimental SDK](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
The compiler did not need a filter-bank operator. One dynamic-size region
contracts samples `[scene, band, row, col]` with filters `[bank, channel, band]`
over the band axis. It publishes and observes the rank-five predictions,
**then** reads the target table, which may overlap the predictions. It
broadcasts the table over scenes and pixels, squares the residuals, then
sums channels, columns and rows in that order. The second output is loss
per scene and bank. The calls are synchronous.

Use a matching **Linux x86-64, Clang/LLVM/MLIR 21.1.8, scalar Release**
installation with experimental regions enabled. Copy this directory out of
the repository. From the copy, set `sdk` to the absolute install prefix:

```sh
set -eu
out=$(mktemp -d)
for caller in check rounding; do
  /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -I"$sdk/include" \
    -c "$caller.cpp" -o "$out/$caller.o"
done
for policy in none reuse-last-use project-broadcast project-then-reuse; do
  dir="$out/$policy"
  mkdir "$dir"
  "$sdk/bin/mdslc-region" score.mdsl --region score --pipeline mlir-native \
    --candidate generated-strict --optimization "$policy" --shared-region -o "$dir/libscore.so"
  for caller in check rounding; do
    /usr/bin/clang++-21 --no-default-config "$out/$caller.o" "$dir/libscore.so" \
      -Xlinker -rpath -Xlinker "$dir" -o "$dir/$caller"
    "$dir/$caller"
  done
done
```

Expect two PASS lines per policy. Use separate processes and library
directories: all four libraries intentionally implement the same entry.
Keep the SDK in place. The adjacent private directories are issuance
evidence, not interchangeable inputs.

- `check.cpp` uses an independent integer scatter oracle on exactly
  representable inputs. It tests ten cases including a late overlapping
  read, empty dimensions, zero contracted length, a transposed target
  shape with the same count, competing failures, partial publication and
  observation lifetime. Source line checks refer to the unedited score.mdsl.
- `rounding.cpp` distinguishes contraction order, separate multiply/add
  and ordered axis accumulation. It requires restoration of the caller's
  upward rounding and pre-raised exception flag.

The [installed regression](../../tests/typed_math/shared.py) also verifies
that the loader uses the intended library and checks the realized plan:
fresh destinations, reuse at sites 8/9, projection at site 7, or
`project-then-reuse` (project 7, keep 8 fresh, reuse the self-map at 9).
The combined policy avoids the same number of dense destinations here as
reuse alone. That is not a timing claim.

## Compare with two ordinary C++ implementations

Use a matching uninstrumented SDK (standard `lib/` layout) with both
`project-then-reuse` and `fuse-map-sum` in `mdslc-region --help`.
The 21.1.8 toolchain alone does not guarantee those options. From the same
copy, with its `clang++-21` and `x86_64-linux-gnu-ld.bfd` on PATH:

```sh
work=$(mktemp -d)
bash controls/check.sh "$sdk" "$work/filter controls"
```

Choose a **new** directory outside the source and SDK. Use single-line SDK
and output paths without `:`, `;` or `$`; spaces are fine. The script leaves sources, objects,
libraries, receipts and the runnable `app` there, including partial work on
failure. Keep both paths fixed. Unlike the walkthrough above, it renames
only the entry and include in each producer/header pair. One C++ caller
links all four distinct entries at once:

| Arm | Implementation | Expected action in `score.mdsl` |
| --- | --- | --- |
| H | `none` | Fresh destinations |
| R | `reuse-last-use` | Reuse at 8 and 9 |
| C | `project-then-reuse` | Project 7 into fresh 8; reuse at 9 |
| F | `fuse-map-sum` | Check 9; fold the square into ordered reduction 10 |
| D | C++ `checked` | Copy on read, compute privately, validate and publish |
| N | C++ `direct` | Write directly; valid disjoint inputs only |

The script inspects policy and site fields, tool hashes and loader paths.
Both C++ controls use strict loops, one FP scope and two owning snapshots.
D checks the tested failure prefixes but doesn't implement SDK source
diagnostics or duplicate all allocation and FP checks. N has fixed success
metadata and omits general validation and recovery. Use live, initialized
storage and a trusted single-threaded environment without interposition.

For each shape (2/5/3/4/3/2 and 2/8/24/32/8/6 in scene/band/row/col/bank/channel
order), H/R/C/F/D run disjoint, late-target overlap and crossed-buffer
successes, plus six failures at frontiers 1, 3, 4, 6, 7 and 13. Crossed
aliases weights, predictions, target and loss; the final write must replace
only the prediction prefix. Each negative also supplies short loss capacity.
N runs just the disjoint success. The caller checks bitwise outputs against
an independent scatter/axis-fold oracle, effect prefixes, snapshots after
overwrite, and FP restoration with upward rounding, sticky divide-by-zero,
FTZ and DAZ (both required). Expect the final lines:

```text
ORACLE,small,62ec0a92a38d086f
ORACLE,large,c370b0617575c1c3
PASS: 92 filter-bank checks (H R C F N D)
```

This is a correctness example for two fixed finite workloads. It does not
time calls, select a policy or establish general equivalence.
