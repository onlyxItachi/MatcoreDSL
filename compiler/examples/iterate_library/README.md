# Two-stage reciprocal refinement

Given a positive divisor `x` and an initial guess `s` for `1/x`, take a
caller-selected number of Newton steps, save the estimate and take a
second, independent count of **additional** steps. In real arithmetic
`s' = 2s - (x s)s` squares the residual `1 - x s`; try `0 < x s < 2`.
This example uses small counts and well-scaled inputs. It does not check
convergence or implement correctly rounded division.

[The producer](model.mdsl) takes `-x` as an explicit invariant, so its
step needs only strict binary32 adds and multiplies. Each operation rounds
separately. The two `iterate` sites reuse the same mathematical step;
publication and observation happen **between** them, not inside it.

[The caller](caller.cpp) deliberately places the checkpoint and final
output in the cell that held `-x`. The second loop still uses the original
value. For `x = 1.5`, `s = 0.5` and one first step, the snapshot must
remain `0.625` even after more steps overwrite the cell and the caller
destroys the result. In a new application, pass separate writable cells
if you need to keep both outputs in storage.

## Build with an experimental scalar SDK

Use a Linux x86-64 [scalar CPU Release install](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install)
with Clang/LLVM/MLIR 21.1.8 and support for [scalar iteration](../../../docs/mdslc/ITERATE_SCALAR_V1.md)
in [shared producers](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
Earlier executable-only iteration builds reject this combination.
From this directory, set `sdk` to the absolute install prefix:

```sh
set -eu
out=$(realpath -e -- "$(mktemp -d)")
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" model.mdsl --region refine_reciprocal \
  --pipeline mlir-native --candidate generated-strict --shared-region \
  -o "$out/libreciprocal.so"
clean /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" caller.cpp "$out/libreciprocal.so" \
  -Xlinker -rpath -Xlinker "$out" -o "$out/caller"
clean "$out/caller"
```

Expected: `PASS: reciprocal refinement`. Both files include [api.h](api.h).
Keep the same SDK in place after issuance and the library loaded while
results or snapshots are live. Use fresh outputs after changes.

The caller compares float bits with ordinary C++ using positive `x` and
subtraction. The strict flags matter: for `x = 1` and `s = 1 + 2^-12`,
one step gives exactly 1; fusing the last product and add gives `1 - 2^-24`.
Zero steps must preserve a negative zero or NaN payload, but cannot bypass
a short input. A second count of `2^63` must fail at the second loop
before a read-only output can fail. With a valid count that output fails
instead. Both failures must preserve the first write and its observation.
