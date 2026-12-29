# Dense iteration seed epochs — independent consumer

Test-only contribution against `1a94d6012a5bdc1e4b26581915e6749bc0b137d4`.
The [harness](../../../compiler/tests/typed_math/iterate_loans.py) issues
the [same producer](../../../compiler/tests/typed_math/iterate_loans.mdsl)
twice with `--optimization none`, once with `--borrow-inputs`. Build-tree
mode uses executables. Relocated mode links one ordinary Clang caller
object separately to the two issued libraries and checks loaded owners.

- Expect only `1:3,6:7` in the opt-in binding. The f2 snapshot feeds f8
  across the f4 publication. All three sites use one strict scalar body.
  Compare typed and lowered calls, handles, masks, recipe dispatch, linked
  adapter-to-leaf reachability, source identity and unchanged math LLVM.
- The [caller](../../../compiler/tests/typed_math/iterate_loans.cpp)
  shifts the first output over both inputs, rereads changed bytes, then
  overwrites that late input before publishing its result. Republishing
  the first result at f13 also challenges zero-step ownership. Check exact
  bits after Result destruction and caller overwrite, including signed
  zero and NaN payloads without arithmetic.
- Check FP restoration, zero-width null buffers at the signed count
  limit, high-bit count failures even when empty, descriptor errors and
  competing faults. Check first failure, source line, completed prefix,
  surviving publications and observations, and untouched guard cells.

Source review only. No compilation, execution, benchmark or qualification
performed here. Integration hook: call
`iterate_loans.exercise(driver, root, sdk, sanitized)` in both modes of
`iterate.py`. Run `driver.typed_math_iterate` and
`driver.typed_math_iterate_installed_relocated` after integration.
For isolation, the harness also accepts `--driver` or `--install-build`
with the usual `MDSLC_TEST_CXX` environment.
