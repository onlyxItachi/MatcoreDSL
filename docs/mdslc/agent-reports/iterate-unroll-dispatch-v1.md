# Literal iterate: private dispatch probe

Base `5846ae287e415582faf581bfbd237d164a8d26b2`. The [test caller](../../../compiler/tests/typed_math/iterate_dispatch.cpp)
is for a test-only link against the issued `tensor.ll`. Sites 2–9 and 10–17
step a scalar and a rank-three grid respectively, each with literal counts
1–8. The oracle checks separate FP32 multiply and add, or rejection with
unchanged storage on a count, site, signature or slot mismatch. It checks
returned bytes, not the absence of transient writes.

Source review only. No compilation or execution in this lane; the integration
owner supplies the fixture, link and execution checks. No public ABI or
artifact import path is proposed.
