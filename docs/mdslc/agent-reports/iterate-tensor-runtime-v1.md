# Dense pointwise iterate: private runtime

Base `c33e7525`. The new private `SessionAbiV2::strictIterateTensor` takes
`(Frontier, uint64_t spec, const Value &initial, float invariant, uint64_t count, Value &out)`
and returns `Status` without throwing. The only accepted signature is
`29 | (rank << 8)`, rank 1 through 8. No count-less map, scalar adapter,
loan, consuming operation, callback or fallback can admit this signature.
The public API, record layouts and previous private IDs are unchanged.

The seed must be an immutable owner of that rank, distinct from the output
slot. A count above `INT64_MAX` fails at the operation frontier, even on
empty shapes. Only the generated-strict general source kit is eligible.
The adapter checks dense extent and storage consistency and enters the
strict FP scope even when no arithmetic will execute.

Zero trips retain the seed handle (`zero_iterations`); positive trips on
an empty domain retain its exact shape (`empty_output`). Neither allocates
nor dispatches. A pointwise step has no effect outside its element, so no
step is due in either case. Retention does not establish unique ownership.

Positive trips on a nonempty input allocate one fresh destination, then use
the existing strong slot once (`generated_strict_tensor_iterate`):

    __matcore_strict_tensor_v2(f, spec, x, nullptr, dst, x_dims, &count, invariant, nullptr)

The extents are copied in axis order. The second dimensions slot carries
one checked count, not an array of RHS extents. Only return value 1, intact
FP controls and a still-successful session permit issuance. Earlier effects
and the previous result slot survive failure.

The general adapter probes cover malformed signatures, wrong roles,
count overflow, missing kit, shared ownership and bypass lifetime, all
three rank-eight allocation sites, FP capture and control faults, reentry
and non-success returns after a scratch write. The strong double checks
`INT64_MAX` transport; it neither executes the loop nor tests its math.

Source checks only: reviewed the private export with `c++filt` and checked
whitespace with `git diff --check`. No build or test run here. Integration
checks include `runtime.closed_host.general_unavailable_v1`,
`runtime.closed_host.general_strong_slot_test_doubles_v1` and
`private_runtime.symbol_contract`.
