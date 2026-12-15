# Executable mathematics — integration ledger, December 12–15, 2026 (UTC)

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

## Integrate vector, rank-three and matrix math

| PR, head | Tested synthetic → landed merge | Common tree | Native runs (PR / push) |
|---|---|---|---|
| #153 `2a3f374c83ae0847962b6ddf22835de4b17e621f` | `ce68ecfcef1cea701b3bb959e826eea712425186` → `aff5889964d5aef6f74814a8bb92dfd6c9368a6d` | `6408804c3354be16563f26453c6abbf3b244fe1e` | 48999015030 / 48999011747 |
| #154 `8efd8d9d0b5a78e3c0560788b80f142e83ba499e` | `e2b4ec6c75409b43efde56452eb440f01369a1dc` → `ac77f31c40ed3506bd9c9892c117d0f85c4ab376` | `460d4c6ce977d225cf5f3337d0675fe50018b301` | 48999076407 / 48999069883 |
| #155 `57694643737b3dcf3c6314fbedd9050ffe1c199b` | `05a6b41688b092da4732802ca546e326d12bbdc7` → `9e240112af2f687a44b65631141757c9875fea93` | `487ce9582c82a51cc1516b585bfb1fc4ce3af9b5` | 49000164132 / 49000126384 |

26/26 checks each. Verified checkouts, matching head and synthetic trees,
retargeted base tree equal to prior head, local merge-tree and actual landing.
No rerun implied by retargeting. #153–154 initially refused the ASan packed
store instrumentation import, not a memory diagnostic. Scoped repair: direct
sanitizer groups 29/35/41, broad 247/250/253 on both events in order. No
blanket ISA claim: #153 recorded 40 AVX-512 skips on push/PR scalar or
row/MLIR-off jobs combined plus one additional occurrence; #154 19 on PR;
#155 19 on PR Debug plus three isolated packed AVX-512 skips.

## Complete dense rank-one to rank-three arithmetic

| PR, head | Tested synthetic → landed merge | Common tree | Native runs (PR / push) |
|---|---|---|---|
| #156 `d4be1ad7e840075ffaaabbf8f8eb77b57860010d` | `82d820368de845f5decd725a36b0d0860ecc1eaa` → `1a52c35141bd1ce96011d262b6a3d143e30f43ae` | `1fb3fd9a9d0764df911a4fd7070e9bf060086d8d` | 49000602145 / 49000571212 |

26/26 checks, all checkout hashes verified. Both events: 411 scalar Release,
410 OpenBLAS Release, ASan+UBSan groups 256 broad and 47 direct each.
Push Debug skipped 19 AVX-512 tests, one additional packed AVX-512 skip
on a separate push job. Retargeting changed the base commit, not either
tree. No manual result promotion. Experimental Linux execution only.

## General mathematics and installed users

Last column: successful hosted job count / CTest skip occurrences across jobs.
Skipped cases are not passes. See below for scope and retry details.

| PR, head | Tested synthetic → landed merge | Common tree | Native runs (PR / push) | Jobs / skips |
|---|---|---|---|---|
| #157 `d0041d2828169e77362e0a208af4cc99547afd30` | `6257ed0b7411ad7c43ce6ced61dc2a1eeabaffbb` → `61fbb1996622a0fe8f86c1485afcb14ad989df64` | `c682fe0848d991687a0fd9310ffa347dcc807ca5` | 49613747169 / 49613734889 | 25 / 43 |
| #158 `766156896aa57130911f3f3f4aa454c6840a6c6c` | `583d1c0d69db18f08bcb82dab6ec3712c98c6630` → `7f1a402b4298b6b03cfdabcce6b215e214a4adb1` | `d807c66822588c8e0ed8cb46fd53ac0911bea398` | 49613750006, 49613751461 / 49613734845 | 40 / 41 |
| #160 `3fcf9837d8908ad0b73d393a6f34a276b150f346` | `b60967e909df619264e6fa9c1d59ff1c627d009b` → `072507d09b9bfd6ace5adf833aa720fd404bdb4a` | `43654fc6eba1ebd28a9fe16b7810dd23c34d98d1` | 49021917066 / 49021911485 | 26 / 21 |
| #161 `a5b2c1bb19531ac0ad475bd2997b49a4fb264ccb` | `55360de0a2db6df2ecf6c594872bafa19d9f7982` → `c3b55a3185b8d39c2856aa148e280e4f5f539a90` | `db9a417e33cab6b0adb0f429e97f9c6ff0fefc6b` | 49021915397, 49021915550 / 49021911331 | 41 / 81 |
| #162 `946b5316a6a955e56ac844e6f6fb5ee4bdd4f307` | `a5266407385bfc84b8da5ec0a42dd910a1da0abb` → `f7cd1ff92f70cdf7df5034762b0b76ad51bec915` | `34a98353b55d9d214a03ade5cebf7536bb2d8d93` | 49021917377, 49021916632 / 49021911545 | 41 / 77 |
| #163 `3a0fcf4c9195037038a0280e11ff70ff238d5906` | `0be1c7fb0da26ea06c982f69317ee0b1853a5012` → `e9bce0e674f31d1704d610c73fca6aa253451475` | `9649cafd3e2a044567b498cce7be2db40e41d892` | 49021916262, 49021916568 / 49021911920 | 41 / 81 |
| #164 `226dfadb04f2e548a3297a1ee4439e4960d2e0d5` | `2de4465eb134c86e42a9089223fbcfb990f049b8` → `a463273a8bfe0951c62f9fe44a157e363e05a60a` | `7aa27396c67afa4259b138cf7e3bddc3ff2bfb65` | 49021917031, 49021918087 / 49021911889 | 41 / 43 |
| #165 `fbddd47f2a2816bb903726a7d6d0bcd80e610418` | `19579fe6f98c796ea4a1f66759ea21ac48cdee4f` → `e5f7d5b156c2e3e7d1894fd5e0ed05a8276e672c` | `e524a2ad7c95242d094327157332d8ca9971101a` | 49022553577 / 49022528234 | 26 / 42 |
| #166 `16869ff50c8ed2b65f2d474b32e75103af6010f7` | `bddf269703e7ae767393decbdd6de5cf1feddcfc` → `1a4bf0c17850fde24ef2a4a2d885c3846559d68a` | `f249f4b2544f5dd54f976eee006ba69fec54f3c8` | 49022599397 / 49022577958 | 26 / 58 |
| #167 `dbd9bfed8c3009a3505979934eba0e68d1aa157d` | `687305f4af3f236cf0eb7b8b04a0e2a6ff3e5c3c` → `0f38ab1a64b2c6a08d892a45e6af67fccb8044ae` | `56cbfa32d8dd5b54f3f7e01f9b118ec7fa61adac` | 49615627125 / 49615429505 | 26 / 98 |

## Qualification details for the second stack

A row counts jobs, not workflows or unique tests. Checked the checkout
reported by each successful job: push means the listed head; pull_request
means the listed two-parent synthetic with the listed head second.
Retargeting a stacked change to main is **not** new execution. Compared the
new preview and local merge tree before each normal merge and checked both
parents and the resulting tree afterwards. No older green result was used
for a changed tree.

- #157–158: cancellations on older heads were annotated as the 90-minute
  limit. The second #158 PR attempt reached 46/53 direct tests. Brought the
  #160 Release and sanitizer job budgets (135 min) forward, changing no
  tests, compiler settings or commands. Only the native workflow changed
  on the new push, so Windows ran on PR but not push. #158 and #161–164
  each had two PR workflow sets. All observed jobs count, including
  duplicates. A queued retry on an old commit is not a pass.
- #158 native run 49613750006 failed before building: apt index retrieval
  from packages.microsoft.com returned 403. Retried only 152789859431.
  Job 152844067249 checked out the same synthetic and reported zero
  failures among 94 tests. Eight successful jobs were carried over, not
  executed twice.
- #160 was tested against #158's earlier head. After the timeout change
  reached #158, #160's preview changed to `8fbdbfac8f9638a56286609f4b63de6dc0c4ea6a`
  but the tree did not: both branches contained the same timeout change.
- The scalar, OpenBLAS, sanitizer, Windows and ARM jobs have different
  scopes. The latter platforms are regression checks, not new execution
  claims. Skips in the table are CTest-level occurrences, not counts of
  missing features or nested test cases.

For #157, #158 and #160–167, respectively, the full OpenBLAS-off scalar
Release CTest scopes contained 414, 417, 422, 423, 425, 428, 430, 430,
430 and 430 cases. OpenBLAS-on had one fewer per PR. Broad ASan+UBSan
scopes contained 256 for #157–158 and 258 thereafter; the separate
direct sanitizer scopes contained 50, 53, 58, 59, 61, 64, 66, 66, 66 and
66. These are scope sizes, **not** unqualified pass counts. CTest skips
in these rows were AVX-512 tests. The checks do not qualify a release,
new GPU execution or general performance. See the [replay guide](general-math-candidate-replay.md)
for the engineering tree, SDK installation, independent filter bank,
local differential tests and exact external-integration scope.
