# Per-pixel compositing with a fixed opacity field

Source-only consumer on `3bdcce2e4968e23a44bf28453effc08aa2430f0a`.
That base lacks the proposed tensor-invariant overload. The region-writing
skill and public guides informed the two-TU interface and effect checks;
the consumer reuses the existing strict test helpers, not compiler internals.

[Producer](../../../compiler/tests/typed_math/iterate_field_user.mdsl):
composite white layers using separately rounded `x + (a - x*a)`. One
opacity field seeds and supplies the invariant of the first iteration.
Publish the stack one float into the original image, read the shifted
background, then apply whole stacks and individual layers using the
computed stack and original opacity respectively. A dead final trial
still checks a separately read opacity field.

[Harness](../../../compiler/tests/typed_math/iterate_field_user.py):
`exercise(driver, root, sdk, sanitized)` issues one baseline MLIR-native
generated-strict producer per mode. Build-tree appends the [caller](../../../compiler/tests/typed_math/iterate_field_user.cpp);
relocated SDK links a separate C++20 object to the issued shared library.
The time-major reference checks bits, caller FP restoration, guard cells,
owning observations and exact failure prefixes. The 38 calls include
equal-volume transposes, empty domains, conflicting shape/count faults
at live site 6 and dead site 11, and short reads at zero trips.

Author checks: source/frontier review and staged whitespace check only.
No builds, executions, SDK inspection, timing or qualification here.
Integration owns driver registration and execution.
