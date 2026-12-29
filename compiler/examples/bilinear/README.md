# Check a bilinear score from ordinary C++

Copy this directory anywhere. Use a trusted Linux x86-64 scalar CPU-only
Release SDK with `carry-reductions`, standard `lib/` layout, and matching
Clang/LLVM/MLIR 21.1.8 with libstdc++. The script uses the system
`/usr/bin/clang++-21` and `/usr/bin/x86_64-linux-gnu-ld.bfd`. The FP tests
require FTZ and DAZ. From the copy, set `sdk` to the installation prefix:

```sh
work=$(mktemp -d)
bash check.sh "$sdk" "$work/bilinear check"
```

Choose a **new** directory outside the source and SDK. Use single-line SDK
and output paths without `:`, `;` or `$`; spaces are fine. The script leaves
objects, libraries, inspection receipts and the caller there, including
partial outputs on failure. Keep both SDK and output paths fixed. Expect:

```text
sdkBilinearH: none
sdkBilinearP: carry-reductions
ORACLE,small-19x43,3887f87f0149f9b8
ORACLE,wide-127x769,ca0b8e7b5c839eeb
ORACLE,tall-769x127,26b3e07ef70c47b2
PASS: 154 bilinear checks (H P C D)
```

[The region](bilinearH.mdsl) reads a row-major matrix A and vector x,
computes y = Ax, then reads v and publishes and observes the scalar vᵀy.
The independent input lengths let a shape mismatch reach GEMV or DOT
after successful reads. Four implementations run in one caller:

- H and [P](bilinearP.mdsl) differ only by entry name in the source.
  Both use `--shared-region --pipeline mlir-native --candidate generated-strict`.
  H uses `none`; P uses `carry-reductions` at GEMV (site 3), not DOT.
- [C](checked.cpp) copies each input on read, scopes FP per operation,
  validates publication and owns a snapshot. Its checks cover these cases
  with live dense storage and axes ≤769, not all SDK failures or diagnostics.
- [D](direct.cpp) runs the same C++ loops used by C, with caller scratch
  and default FP. It requires valid disjoint buffers and has no result API.

The [caller](consumer.cpp) checks three shapes with dyadic inputs. Scaled
by 512 the score numerators are −1451, −19823 and 17841 respectively.
Every partial numerator is bounded by 125 × rows × columns < 2²⁴.
Both integer contraction orders agree with the separately rounded f32
oracle. The hashes are FNV-1a-64 of each score's four bytes, low byte
first. These exact scores cannot distinguish fused or reordered arithmetic;
13 additional cases include empty axes, signed zero, subnormals and short
and eight-term order and multiply/add discriminators at both sites.

H/P/C also test output at A+1, x+1 and v+1, seven competing or isolated
failures across sites 1–6, and restoration of upward rounding, a sticky
divide-by-zero flag, FTZ and DAZ. Snapshots must survive result destruction
and output overwrite. H/P check failure locations against the unedited
producers. The script checks schedule fields, matching DOT LLVM, tool and
library hashes and loader paths. The caller checks both live entry owners.
Use a trusted loader without interposition; private receipts are not inputs
to compilation. This is a correctness example, not a benchmark.
