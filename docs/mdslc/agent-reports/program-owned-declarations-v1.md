# Program-host declarations: what a clean entry cannot prove

[Issue #117](https://github.com/onlyxItachi/MatcoreDSL/issues/117).
Scope: experimental `mdslc-region --program`, not an arbitrary separately
compiled client of an issued shared library.

## Observation

At #172 head `61f33f9e4c983c9424e054d31c3f0759e1c41ec7`, a fresh relocated
Clang 21.1.8 scalar SDK accepted the ordinary three-source fixture and
the control exited 0 with `PASS authenticated_multi_tu 37 checks`. Replacing only the ordinary main
TU with [this member-only case](../../../compiler/tests/program/fixtures/main_member.cpp)
also published an executable. The header bytes and selected free-function
signature did not need to change. A member attribute can give a destructor
an incompatible return contract. Do **not** execute the altered program.
This demonstrates admission, not a miscompile of a well-defined C++ program.

Local control and candidate digests (SHA-256):

- Installed SDK receipt: `b8c3eae9f4d17f6d83fdf8a44314df3193a4fe3ed49e0aafed05c3cff95374eb`
- Control: `ba34889c22569a45e18dc4129bbb7eeb13cfae498b3d14782cab1862698a29e0`
- Altered, never run: `e4ac85f865c4f904a7cf47a96c6786176052a3af08e4ecf76036c7a1c87dd1ad`
- Experiment record: `5d1d24f472347e44116ae3cda7283d7889416777f613782c565be8d6b0dd045c`

## Boundary

Share declaration discovery between semantic admission and the program
host scanner, in capture and replay. A host with no interface header is
still allowed. A definition of the owning Result or Observation demands
physical header evidence even in a utility with no selected calls. A
name alone never authenticates one. Qualify implementation types globally;
a C++ linkage block must not hide the actual storage declaration. This
does not select a linkage-wrapped region entry, run user code in Sema or
create another mathematical authority.

The required negative outcome is a diagnostic before cross-TU linking
and publication. Preserve ordinary utilities (including independent
templates and unrelated classes), pristine execution, and the independent
[LLVM ABI controls](program-declaration-abi-controls-v1.md). Check
`driver.program_independent` and `driver.program_independent_declarations`,
the program driver suite, installed positive
and negative cases and `codegen.program_call_interface_v1`. These tests are
acceptance requirements, not proof of whole-program C++ or ODR validation.
