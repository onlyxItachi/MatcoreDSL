# Scalar RHS map guard

On base `501c82e8`, the private `checkScalarRhsMap` retires a dense strict
f32 add/sub/mul/div producer with no tensor RHS. The shared guard checks
RHS presence against the validated signature before binding shapes. It
retains candidate, extent and FP checks even for empty values. There is no
allocation, leaf call or result issuance. The compiler must bind the original
scalar SSA operand and arithmetic to the terminal leaf separately.

Source review and `git diff --check` only. The integration owner runs
`runtime.closed_host.general_unavailable_v1` and
`runtime.closed_host.general_strong_slot_test_doubles_v1`. Added cases cover
invalid signatures/operands, tensor-versus-scalar refusal, candidate checks,
FP restoration and capture failure, sticky effects and empty inputs. These
adapter tests do not establish compiler binding or numerical correctness.
