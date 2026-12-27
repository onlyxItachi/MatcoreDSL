# Adjacent strict map pairs: independent tests

Test-only handoff against `ec685cf1e460e440d129e8c45847af6ec5df53e8`.
[Harness](../../../compiler/tests/typed_math/map_pair.py) ·
[region](../../../compiler/tests/typed_math/map_pair.mdsl) ·
[oracle](../../../compiler/tests/typed_math/map_pair.cpp).
The integration owner supplies the optimization and CTest registration.

- `--driver PATH`: issue the same rank-eight source with default fresh
  maps and with `--optimization fuse-map-pair`. Also force a rank-one
  add/multiply graph into the general kit. Seven source refusals exercise
  single-sided uses, a scalar input, an intervening effect and later
  extent, selection or publication uses. Six driver refusals exercise
  incompatible modes or duplicate policies. Check no output on refusal.
- `--install-build DIR --cmake PATH --bindir DIR`, with `MDSLC_TEST_CXX`:
  relocate before issuance. Link one ordinary C++ object separately with
  the fresh and fused-plus-retirement libraries. Verify the loaded library
  and SDK runtime. This comparison changes two policies; it is not timing
  evidence or an isolated measurement of either mechanism.

Both rank-eight controls use independent rounded scalar operations,
bitwise checks except for NaN payload/sign, caller FP restoration, shifted
aliasing, owning observations and exact failure prefixes. The source has
five expected guard sites (5, 10, 13, 16, 19). Pair 5→6 excludes 6→7.
Site 11 survives publication at 12 until its redirected use at 14.
Equal-volume and empty mismatches must fail at 5 after the first observation.
A short final publication fails at 21 without affecting earlier results.

Check bound stages, fresh signatures, ordered control and success-edge
retirements, scheduled scalar use-def chains, linked guard/leaf edges and
instrumentation when enabled. This samples two ranks and six ordered
operation pairs, not all possible signatures or arbitrary graphs.

Local test-author checks: cache-free Python syntax compilation and staged
whitespace review only. No C++ compilation, driver, CTest, sanitizer,
installed execution or performance run in this worktree. Those checks
require the integrated producer and are not claimed here.
