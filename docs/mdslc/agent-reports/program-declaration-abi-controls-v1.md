# Independent program declaration ABI controls

Base: `9ee2c81b2c6c856854ba6e275244d3ef059b88fe`. When source admission
rejects ambient packing, the source fixture no longer reaches the LLVM
declaration comparison. The independent `codegen.program_call_interface_v1`
test keeps its 36 call checks and adds eight checks on declarations.

The probe copies the real Clang fixture's foreign declaration into a separate
module in the same context, without callers. For Result `sret` and Storage
`byval`, an equivalent separately identified record must compare equal and
reversing only its packed bit must fail `sameAuthenticatedHostABI(..., false)`.
For opaque indirect Storage on AArch64, adding `byval` instead tests an ABI
change, not pointee layout. Both controls and mutations must verify as LLVM.

Agent validation: `git diff --check` only. Builds and execution, including
the exact 44-check assertion, are reserved for integration. No target run or
new compiler authority is claimed.
