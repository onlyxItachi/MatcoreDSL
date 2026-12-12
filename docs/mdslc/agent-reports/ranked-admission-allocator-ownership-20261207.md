# Ranked admission: prebuilt Clang/MLIR allocator ownership

Source `d792cdd641f4f62b1cfa003e11510963d619aca6`, PR #151. Its
[ASan+UBSan diagnostic job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47702928850/job/146250861040)
checked out `b6d398e`, whose entire tree equals the source head. The existing
`driver.closed_clang_diagnostics` failed before the broad 241 and direct 17
test groups ran. It is a real compiler/dependency integration failure, not a
generated GEMV numerical error or a sanitizer pass.

ASan reported a 32-byte write into user-poisoned storage, 184 bytes into an
LLVM 4096-byte bump slab. The write occurred in a SmallVector move during
prebuilt `mlir::Dialect::addType` / `BuiltinDialect::initialize` while
constructing the MLIR context. The allocation stack contains the executable's
weak `llvm::BumpPtrAllocatorImpl<llvm::MallocAllocator,4096,4096,128>::AllocateSlow`.
Mixing an instrumented slab slow path with upstream non-instrumented
allocation fast paths breaks the existing allocator ownership contract; the
SmallVector copy detects the damage but is not the registry owner to change.

Differential evidence (existing **Release** objects, not post-fix ASan
evidence): `nm -C --defined-only` finds no such allocator definition in
`dc32a2d`'s `ClosedRegionAdmission.cpp.o`, but finds a weak definition in
`d792cdd`'s same object. `objdump -drC` identifies that object's caller as
`Admission::vectorType` → `Redeclarable<TagDecl>::DeclLink::getPrevious`
→ `AllocateSlow`. The new ranked path used the inline
`CXXRecordDecl::getDefinition`, whose `dataPtr` can complete the redeclaration
chain locally. The retained frontend precedent in `ProgramHostInterface.cpp`
uses `TagDecl::getDefinition`, an out-of-line query in the pinned Clang
package. This change selects that same API; the actual definition, template
identity, specialization kind, physical header, redeclarations, attributes,
element type and rank still undergo the original checks.

No ASan instrumentation, allocator shadow handling or negative control is
disabled. As of this source-only fix, no new object, driver, sanitizer result
or hosted requalification has been observed. Check the corrected admission
object for absence of the conflicting weak allocator, then run the actual
diagnostic driver, allocator-protocol test, original refusal tests and
outstanding sanitizer scopes against the fixed producer.
