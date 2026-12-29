# Last use across dynamic steps: peak payload, not latency

The rank-five [exposure program](../../../compiler/examples/iterate_exposure/README.md)
reads a signal, advances each sample, publishes a checkpoint, observes
that storage, advances the **value** again, reduces axis 2 and publishes.
We ran the unchanged external region with and without
[`--retire-temporaries`](../../mdslc/ITERATE_SCALAR_V1.md#drop-dead-outer-handles).
The flag shortened lifetimes; **it did not eliminate a counted payload request**.

## Observed on Linux x86-64

Shape [2,3,k,5,11]. All sizes below are bytes of *requested* payload.
Cumulative and retained columns are the same for both policies.

| k | steps | checkpoint vs input | cumulative | peak baseline | peak retire | held observation |
|---:|:---:|:---|---:|---:|---:|---:|
| 13 | 3,5 | disjoint | 69,960 | 69,960 | 51,480 | 17,160 |
| 13 | 3,5 | shifted one float | 69,960 | 69,960 | 51,480 | 17,160 |
| 13 | 0,5 | shifted | 52,800 | 52,800 | 51,480 | 17,160 |
| 13 | 3,0 | shifted | 52,800 | 52,800 | 35,640 | 17,160 |
| 13 | 0,0 | shifted | 35,640 | 35,640 | 35,640 | 17,160 |
| 3 | 1,1 | shifted | 17,160 | 17,160 | 11,880 | 3,960 |
| 0 | 2,4 | empty | 1,320 | 1,320 | 1,320 | 0 |

For k=13 and two positive counts, the peak went down by 26.4%.
With retirement the input payload died before the third request instead
of after the fifth. Both releases happened inside the call.
The first state outlived its publication and observation until the second
advance consumed it. With zero steps the corresponding advance shared
backing with its seed. Releasing a handle need not free that backing.
For k=0 the nonempty reduction output still had 330 elements.

The [untimed observer](../../../compiler/benchmarks/temporal/lifetime/probe.cpp)
interposes ordinary replaceable C++ new/delete on the caller thread.
For these shapes it checks the number and sizes of all requests over
512 bytes against the predicted read, positive stages, observation and
reduction. An entry like `f1:17160@2I` means the request attributed to
frontier 1 was deleted after two counted requests, inside the call;
`H` means on dropping the held snapshot after the result was destroyed
and the original data overwritten. These are intervals, not exact
instruction locations. For example, release after the final allocation
cannot distinguish the last scheduled drop from function cleanup.
The schedule ledger and generated IR checks are separate evidence.

Each policy ran the seven successes plus six descriptor/count failures
and six allocation failures (each large request for 3,5 in turn and
the empty-input sum). The observer checked output bits, guards,
source-located status, ordered publication and observation prefixes,
snapshot validity and release. Both the build-tree pair and the separately
relocated SDK pair passed; printed traces matched. No claims about RSS,
small allocations, allocator internals, sanitizers, other libraries,
unobserved threads or speed. Interposition is specific to this experiment,
not part of the consumer contract.

## Reproduce

Use a matching uninstrumented scalar CPU Release SDK with Clang, LLVM
and MLIR 21.1.8 and libstdc++ as in the example. From the repository root,
set `sdk` to its absolute prefix. Compile the observer in its own source
directory: `api.h` is the exposure example’s, not the temporal timing suite’s.

```sh
set -eu
src=compiler/examples/iterate_exposure
out=$(realpath -e -- "$(mktemp -d)")
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
probe=compiler/benchmarks/temporal/lifetime/probe.cpp
cxx() { clean /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 \
  -ffp-model=strict -ffp-contract=off "$@"; }
cxx -I"$sdk/include" -I"$src" -c "$probe" -o "$out/probe.o"
arm() {
  dir="$out/$1"
  shift
  mkdir "$dir"
  clean "$sdk/bin/mdslc-region" "$src/exposure.mdsl" --region exposure \
    --pipeline mlir-native --candidate generated-strict --shared-region \
    "$@" -o "$dir/libexposure.so"
  cxx "$out/probe.o" "$dir/libexposure.so" -Xlinker -rpath -Xlinker "$dir" \
    -o "$dir/probe"
  clean "$dir/probe" "$@"
}
arm standard
arm retire --retire-temporaries
```

Expect `PASS exposure retire=0` then `PASS exposure retire=1`. The probe
argument changes expectations, not DSO behavior. Check each arm's resolved
library and private manifests independently. The source context must match,
the binding and derivation must differ, and only retire has
`retired_tensor_handles=2:1,5:2,6:5`. The recorded checks included the
shared library, candidate and all 51 source-pattern stage digests.

Local pins (2026-12-29 UTC; raw logs and binaries not distributed):

- Compiler and example: `47d9e2ce9e35c293c315be08f5099d398879152a`
- Observer SHA-256: `1b0d580fd9106f3a9f087a45c2cf16c8f3e176be5ac0fac48fa6badae7f42a29`
- Build-tree receipt SHA-256: `05efcb422c70630e2e807be8c280ec7ad0be46596a7dfc5cca100099973f1dd6`
- Relocated receipt SHA-256: `7b24cb6168e286ad8e8df80d42a3537dcd711337b7e66076ccb7caf9ca35d64d`
