# Root reuse in strict map chains: independent caller

Fixture written against `8f7459c6b22ebfee8e27c85eac3537eba0dad0de`.
[Region](../../../compiler/tests/typed_math/root_maps.mdsl) ·
[caller](../../../compiler/tests/typed_math/root_maps.cpp) ·
[driver](../../../compiler/tests/typed_math/root_maps.py).

The variance combination is intentionally evaluated in two orders:
`(x/(x+y))*y` and `x*(y/(x+y))`. The opcode lists agree; the operand
positions do not. For x=1, y=5 the required f32 results are respectively
`3f555556` and `3f555555` (hex bits). Both original snapshots must also
survive a shifted write through Y, overwrites through X and a late Y read.
A middle-axis drift sum and an eight-operation round-trip loss exercise
source-ordered folds. The oracle rounds each step separately, compares
non-NaNs bitwise and accepts NaNs by class. It checks caller FP restoration,
owned observations, empty seeds and the publication prefixes at the first
map mismatch and a late capacity failure. No timing claim.

Run from the repository root with a suitable scalar build:

```sh
python3 -B compiler/tests/typed_math/root_maps.py --driver /path/to/mdslc-region
MDSLC_TEST_CXX=/usr/bin/clang++-21 python3 -B compiler/tests/typed_math/root_maps.py --install-build /path/to/build
```

Each mode requests one fresh and one fused-with-retirement compilation
of the same source. The installed mode links the same ordinary caller object
twice. The test checks source and stage bindings, site and retirement
frontiers, coarse fused/scheduled storage and linked adapter reachability.
It does not parse the new recipe suffix or test proposal substitution.

Author checks only: Python `-B ... --help` loaded the harness; independently
rounded f32 samples confirmed the weights, contraction discriminator and
fold controls (2^24 and 2^-50). The first finite dataset gave a zero loss;
three inputs were changed to exercise two separate half-ulp additions.
No compiler build, region admission, execution or SDK validation by this
author; integration owns those checks.
