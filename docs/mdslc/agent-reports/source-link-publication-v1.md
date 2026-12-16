# Compiler-owned host IR and source executable publication

Base: `b6536f3`. The executable/object driver previously froze the first
snapshot of `host.ll` without comparing it with the compiler's emitted bytes.
The typed in-memory pairing and later unchanged checks covered different
boundaries. The first snapshot now checks the same SHA-256 identity as shared
region publication, and Clang receives that snapshot's path.

For source-issued executables the private bundle is part of the loader search
path. A basename such as `trial:combined` could split the path despite a
correct candidate `DT_NEEDED`. Apply the shared region's absolute-directory
policy (no `:`, `;` or `$`) only to embedded directories. Require the linked
ELF's single `DT_RUNPATH` to match Runtime, private bundle, optional provider
and accelerator directories in first-occurrence order; refuse legacy RPATH.
Keep the existing candidate name checks and no-clobber publication. A shared
region does not load its bundle. This does not enforce the loader environment
or protect files after publication.

Controls added to `driver.source_pattern.connected` and `.refusals` inspect
the bundle entry, exercise ordinary punctuation and spaces, and require clean
refusal of loader syntax. Both source-pattern phase-mutation variants check
the first snapshot against substituted staged bytes and the final verifier
against a redirected in-memory ELF copy with unchanged candidate name.

Handoff: source and diff inspection only. Builds, CTest, installed/relocated
execution and timing were not run by this agent. No qualification or
performance claim.
