# Weighted panel: where are the allocations?

This **untimed** external C++ consumer of the [weighted panel](../../examples/weighted_panel/panel.mdsl)
asks which values still require a heap request and which bytes must outlive
the result. A faster kernel is a different experiment.

Use Linux x86-64 with a matching uninstrumented scalar Release SDK
(Clang/LLVM/MLIR 21.1.8, libstdc++, no OpenBLAS), Python 3, Clang++ 21
and binutils. Start at the repository root, set `sdk` to the installed prefix
and `out` to an existing scratch directory. The leaf must not exist.

```sh
python3 -IB compiler/benchmarks/weighted_panel_requests/run.py --sdk "$sdk" --out "$out/run"
```

The runner uses repository test helpers to check the issued artifacts. It
builds **one** C++ host object and separately issues and links 14 shared-region
variants of **one** source. Each executes in a fresh process. Look for all 14
`PASS` lines and a final `receipt.json`; preserve that file, each arm's
`requests.txt`, the private bundles, SDK identity and exact revision.
A partial directory is not a pass. Reproduce into a new directory.

| Arm | Explicit policy beyond strict MLIR-native baseline shims |
| --- | --- |
| none | No optimization |
| chain | Fuse map chains |
| bridge | Fuse broadcast into a mapped reduction including upstream maps |
| chain-ordered / bridge-ordered | As above, add input-order traversal |
| chain-loan / bridge-loan | As **ordered**, add borrowing for the two panel reads |

Suffix `-early` adds temporary retirement. Compare loan arms with **ordered**
controls to isolate borrowing. Compare each arm with its own early variant
to isolate release timing.

Success rows record request sizes and the request count at deletion
(`bytes@count`). A request is live through that count. The peak is the maximum
sum of simultaneously live requested bytes. Retained bytes belong to the
observation after the result dies. The host checks bit patterns, shifted
input/output overlap, surviving observations, empty extents, overflow and
the failure frontier for each injected request denial on the small shape.
A late denial must not undo the earlier publication.

The probe intercepts ordinary throwing C++ new/new[] on the calling thread
during the region call and tracks their deletes. It does **not** measure
the allocator's usable size, RSS, all process allocation APIs, stack, traffic,
bandwidth or elapsed time. Payload identification and the byte forecast
are specific to this build and library layout. Investigate a mismatch;
the forecast is not a stable ABI.
