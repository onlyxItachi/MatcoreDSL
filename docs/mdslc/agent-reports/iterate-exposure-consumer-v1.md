# Rank-five exposure: first SDK trial

2026-12-29 UTC, `exposure-first`. The source author used the region-writing
skill and public guides at `29855c2e523dadbfe551e64ca35e9ff6f2fb2197`
and the installed header, without consulting compiler implementation or
tests during authoring. The integration owner reported `PASS: exposure`
on the first unmodified external submission: shared producer, separate
caller, seven cases including the late count and publication failures.

Issuer: `5846ae287e415582faf581bfbd237d164a8d26b2`, Linux x86-64,
scalar, uninstrumented Clang/MLIR 21.1.8. The owner used the
[same flags](../../../compiler/examples/iterate_exposure/README.md)
from the external source directory in a clean environment. SHA-256:

```text
4185cd69e015bd982cec7d4a1643e8ccd9f37146f865a35f8ce759d49c0501f6  mdslc-region
aa2c42a399db0ea42ad16bcaf700faa5f964a0bdc10aa3bbdfaf62dfbb536ba1  api.h
227965086a56493d373c5fc15d7c91cce87195e0270744f65d1d0648b45fd8b3  exposure.mdsl
ff243dc60206c897513fa2e993a63e4b29c6956f4cad4dc6b3e99082a56b1f4c  main.cpp
```

The three example files match that submission byte for byte. The port
had source and Git hygiene checks only; the external run is not a rerun
from the repository root, hosted CI or a benchmark.
