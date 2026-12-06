# Rank-preserving dense tensor mathematics

Candidate extension of [vector maps and reduction](VECTOR_MAP_REDUCTION_EXECUTION_V1.md).
The first higher-rank execution envelope is **rank three, dynamic extents, dense
host f32, same-shape Add and ordered whole-tensor Sum**. Other ranks, layouts,
operators and targets do not acquire authority from the reusable implementation.
This is experimental language work, not a public syntax or ABI freeze.

## One mathematical model

The existing frontend-neutral Program still owns types, dimensions, immutable
values, storage resources, numerical permissions and ordered effects/failures.
Rank-three addition is the same `ElementwiseBinary(Add)` as rank-one addition;
rank-three reduction is the same `Sum` with all logical axes. No rank-specific
semantic operation, independent type checker or second semantic authority exists.

The existing verifier can now return derived value types after **whole-Program
success**. These facts are neither source authentication nor dominance evidence.
Branch-local IDs can have types without being available at another use site.
The native realization separately qualifies each operation/type combination;
future neutral admission cannot silently select an already-existing math leaf.

Source overloads name `tensor_view<float,3>` and `tensor_value<float,3>` explicitly:
`read(view,d0,d1,d2)`, `extent(value,literal_axis)`, `add`, `sum`, `publish`, and
`observe`. The canonical primary template, actual header origin and every resolved
declaration remain authenticated. An axis must be an in-range integer literal;
its ordinary exact conversion to `Shape` is accepted. A computed or dynamic axis
and an unqualified specialization are rejected. Public C++ descriptor spelling is derived from
the sealed frontend binding, not from the neutral mathematical rank. No
reinterpretation of a typed view as legacy `Storage` is authorized.

## Axes, numbers and effects

- Addition requires equality on **every axis**, even for empty inputs. Equal
  element counts do not establish equal shapes: `[2,3,4]` differs from `[4,2,3]`.
- Sum starts at positive zero and visits coordinates lexicographically, with
  the last axis fastest. Every step is strict f32 `accumulator + element`;
  row partial sums, reordered axes and reassociation are not this operation.
- Every extent must fit the semantic index domain. An unknown extent may be
  zero: `[n,MAX,MAX]` needs a runtime total-size check, not a false static
  rejection. An all-known nonempty **element-count** product outside the signed
  index domain is a static error. Every known axis is checked even in an
  otherwise empty or dynamic shape. Byte size, address range and capacity are
  separate runtime checks.
- Mathematical shape is not physical strides. An empty valid shape may have
  an unrepresentable hypothetical suffix stride; the runtime must not compute
  or pass that stride to a leaf it never needs to invoke.
- Private tensor results preserve their full shape. The current CPU realization
  owns payload and shape metadata; failures cannot issue a partial value or
  scalar, or advance publication/observation. Future materialization decisions
  remain below semantic IR and require their own legality evidence.

The immutable original witness records all-axis equality and the strict
lexicographic reduction contract. Each emitted dimension getter is consumed
exactly once by its own checked read; types or a matching getter count alone
are insufficient to authenticate an executable dependency.

## Structured realization

A shared rank-parameterized recipe produces actual rank-three Tensor/Linalg
payloads and rank-three MemRef bodies through One-Shot Bufferize. There is no
count-only flattening step. Maps retain the caller-owned destination without an
extra allocation or copy; Sum uses one fixed internal f32 accumulator.

Before CFG/LLVM conversion, the issuer inspects the actual upstream-generated
SCF nesting, dimension bounds, unit steps, coordinate indices, accumulator seed,
updates and final load. A reduction iterator label does not by itself prove
strict order. The source graph's actual typed function is moved into issuance.
The private M3 ABI and source-bound rank-three kit are distinct from the existing
rank-one kit; older routes and default selection remain unchanged.

## Evidence and remaining gates

The [frontend review](agent-reports/rank-three-admission-review-20261207.md) and
[realization review](agent-reports/rank3-realization-and-independent-source-review-20261207.md)
record the shape-product and getter-use counterexamples and separate target
qualification. At `ed1e268`, the Linux x64 issuer and source-proposal tests
passed (2/2), and two actual source programs passed 20 success/failure cases.
The [retained-artifact audit](agent-reports/rank-three-retained-elf-audit-20261207.md)
connects their source control graphs to their owning ELF objects. This receipt
does not establish relocated installation, full regression, hosted sanitizer
coverage or qualification of later diagnostic edits.

The actual source fixtures distinguish all six three-axis reduction orders
and cover rectangular shapes, same-count/empty mismatches, late overlapping
reads, IEEE values and the dynamic-zero overflow boundary. Header, shape-metadata
and payload allocation failures are exercised separately by the runtime adapter
test double, not injected into the source executables.
No stride/view, tensor broadcasting, automatic rank generalization, GPU,
performance or zero-copy claim follows. Dense matrix Add/Sum through the legacy
matrix spelling remains useful follow-up work, not impossible or replaced by
this axis-preservation experiment.
