# Source-owned strict pair: preregistered controls

The fusion phase compares hybrid/native × none/strict-fused-pair on the same
prefix-A/observable-E source. The original forwarding workload continues to
publish and observe intermediate C; its results do not enter this comparison.
The two fixtures share a timer, pinned workload sizes, reserved Result retention
and independent scalar oracle. Native ABI bridges are explicitly baseline.

The runner gates timing on the actual public-to-checked-adapter-to-local-leaf
paths (stock single/pair versus the matching source-issued single/pair), stock
LLVM/object parity, Runtime identity and C/D source-bound control. Fresh
per-process tokens, exact launch order, original raw samples and all complete
pairings are required. See the benchmark README for the thresholds and scope.

Verification here: eight Python analysis tests passed, including incomplete
blocks, reordered/replayed launches and samples, incorrect call verification,
and fabricated summaries. No compiler build, source execution, sanitizer run
or measurement was performed in this worktree; integration owns those gates.
