# Filter-bank controls: external consumer

Base `61f33f9e4c983c9424e054d31c3f0759e1c41ec7`. The
[copy-out recipe](../../../compiler/examples/filter_bank/README.md#compare-with-two-ordinary-c-implementations)
ports the Dec 17 filter study's **untimed checks**, not its launch,
artifact audit or timing protocol. No compiler, SDK, defaults or CI changes.

Source inspection: the example producer/header match the study pins.
`controls/native.cpp` and `native.h` match the original SHA-256 digests
`03faa9ee1cd030936b36a763390d0d3a46aedf9bd4c0e1bcc00cb0a5e65a99da`
and `2b4d5d0d33c2af9533fe75b9c2ae35582900479b4e2c2855cfc226120e6fe64a`.
The caller retains the two data streams, per-operation rounding, 92 cases
and observation lifetimes. It checks the recorded disjoint oracle hashes
and refuses unsupported MXCSR controls. No CPU pin, timers or private links.

No build, test or execution attempted by the authoring agent. Installed
validation belongs to the integration run. No coverage claimed for injected
failures, arbitrary descriptors, other targets or performance.
