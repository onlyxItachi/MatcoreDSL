# Region guide and row-distance consumer

Base reviewed: `b6536f3da71d417293d483bade8aa4d2df4395e4`. Documentation and an
external consumer only. Compared [guide](../WRITING_REGIONS.md) spellings with
`compiler/include/matcore/region.h`, frontend admission, Program shape rules,
MLIR-native graph checks, hybrid emission and runtime validation. The unannotated
shared prototype follows `ClosedRegionAdmission.cpp`'s header-prototype rule.

[Reproduction](../../../compiler/examples/row_distance/README.md) uses one C++20
client and separate libraries. Source review predicts broadcast projection
at step 3 **or** private last use at 4 and 5, per `ClosedHostDerivedPlan.cpp`.
The short-reference case should fail at step 3 after two successful reads.
The client checks ordered f32 results, empty reductions, an owning observation
and the failure prefix. Also see the standalone projection invocation in the
guide.

No build, test, execution or benchmark run by this author; no run failures
to report. Installed SDK execution belongs to integration. Expected outputs
above and in the instructions are not validation receipts or speed claims.
