# Typed matrix view admission — 2026-12-12

Base `d00ffc4e916366382106a7b045c861d110e3759e`. This slice admits the
canonical implicit `tensor_view<float,2>` as an external matrix descriptor
for `read(view, rows, columns)`, `publish(Value, view)` and `observe(view)`.
The immutable matrix type remains `Value`, with `rows` and `cols`. No
`tensor_value<float,2>`, new arithmetic, rank conversion or layout cast.

Admission keeps the original C++ descriptor kind and parameter ordinal,
even though both matrix descriptors have the same neutral f32 tensor type.
The mixed case checks source replay, distinct resource IDs, shape queries,
ordered publication/observation, a dead read and rejection of a binding-kind
substitution. Negative fixtures cover specializations, explicit instantiation
declarations, primitive redeclarations, descriptor reconstruction, casts,
wrong element/rank and unsupported overloads.

Static checks: Clang and ordinary declaration sets agree on all 40 operations;
annotation names match. All 37 prior signatures are unchanged. Scoped
`git diff --check` passed. No build, CTest or CI run by this lane.
Integration owns `frontend.experimental_region_admission`, regenerated header
identity, route exclusions, checked adapter, aliases, failure prefixes and
end-to-end qualification. Admission alone grants no executable authority.
