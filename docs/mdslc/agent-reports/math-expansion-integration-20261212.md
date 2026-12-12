# Executable mathematics — integration ledger, December 12

All entries use normal merges. A new GitHub synthetic checkout after retargeting
is not a CI run. For each of the first three PRs, an independent reviewer compared
all 15 pull-request and 11 push job checkouts. The tested merge tree, tested
head tree, retargeted tree and actual landed tree agree. All 26 checks succeeded
per PR. No rewrite, bypass or squashed dependency. Original base: `4edbdaa42ef49aab47ae5254a1ec8fbe869b779e`.

| PR, head | Tested synthetic → landed merge | Common tree | Native runs (PR / push) |
|---|---|---|---|
| #150 `1dc351563ce137faa321b393317b37c664ff126c` | `bef036f6fb4c738e3803db9114949a1621e98100` → `2642e287f61a7e21cc903e7031940da4218bcce6` | `b3ef45047e83ad31f47b05e6917e2be0feaca582` | 47707277484 / 47707271514 |
| #151 `017bc6e40548b2d4a4505f2eed5cf44ab8bf281c` | `915b1e9f8a9a49cc0d12a5f81caf91a11a61703f` → `5630048a642b00575f8a31df3790f0603eeb5500` | `b85690b450b3be9a71d2f37cf08adb29d2ff6a5c` | 47707278480 / 47707272941 |
| #152 `72948c3e3bebe498b06a7ab2cdf4f1f18e4910d7` | `a04d4b586d92ef4b858e855cb4fb03929b4d5391` → `d579203d85c225d5d306d7b61b05449671358082` | `d089015dc90333999f0eba3b48704b2c25ea7114` | 47711734473 / 47711730228 |

In order, PR scalar Release passed 375/375, 381/381 and 387/387 without
OpenBLAS; with OpenBLAS 374/374, 380/380 and 386/386. Direct ASan+UBSan
scopes passed 12/12, 17/17 and 23/23 on both events. Other profiles do not
imply full AVX-512 coverage: 19 skips in #150 push scalar, #151 PR row and
#152 PR broad sanitizer; one skip in #152 PR MLIR-off. Windows and ARM checks
are regressions, not qualification for new mathematical execution.

## What this establishes

The baseline graph is source-derived, not a literal pair. One shared Program
verifier distinguishes ordered tensor reads, by-value f32 SSA and rank-zero
storage. An actual strict GEMV (normal or transpose) can feed DOT and scalar
multiply/add before explicit publication. Existing specialized schedules retain
their narrower gates. See the [owner direction](../MATHEMATICAL_EXPANSION_DIRECTION_V1.md)
and each PR for detailed admission, ownership and falsification evidence.
