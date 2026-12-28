# Sensor energy: original consumer and adaptation

At `c74ca85c6f9724da530d17a303e7700bb4286bad`, the independent installed
SDK run recorded 11 passing cases in each of two separate processes
(`none` and `fuse-broadcast-reduction` with input-order traversal, borrowing
and retirement). The original receipt records four expected failures per
process and the fused sites listed in the [example](../../../compiler/examples/sensor_energy/README.md).
Original consumer SHA-256: `85b56ab658ae273b1770154cd2addeebd8d9a52356803a037632e8542e5fc2dd`.

The checked-in producer and declaration are byte-identical to the independent
inputs. The consumer retains the output-major oracle and adds five cases:
`x+1` overlap, separate row and column mismatches, both output faults, and
a grid mismatch competing with both output faults. It checks full backing
buffers, destination guards, completed and effect frontiers, and exact source
locations for this producer. The two builds use fresh directories and a
shared, separately compiled caller. No compiler, SDK or default changes.

Author checks: compared producer/header bytes, reviewed source sites and
runtime status updates. No build or execution in this authoring step; the
11-case receipt does not qualify the adapted 16-case consumer. No timing,
allocation measurement, general alias proof or release claim.
