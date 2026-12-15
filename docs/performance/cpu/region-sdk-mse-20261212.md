# Checked MSE region vs direct native loop — December 12, 2026

Negative result. Source 71a3fc42abd6fcb93bd06a8789a7122fc91d05db,
[fixed harness](../../../compiler/examples/aten_mse/bench.cpp),
[region and library receipt](../../mdslc/REGION_SHARED_SDK_V1.md).
Linux AMD Ryzen AI 9 HX 370, microcode 0xb20401b, performance governor,
glibc 2.43, taskset CPU 10, no concurrent builds. Single-thread, warm.
Clang 21.1.8, C++20 -O3 -fno-fast-math -ffp-contract=off -fno-lto for the
host. Release generated-strict DSO (scalar installation, normal -O2 leaf).
Benchmark ELF SHA-256 04a059416bdf85c3acab9540988f5cadfd8f0b68bbe68753cfad3f8cc9a5551a.

Same fixed disjoint caller input/output buffers; every batch checks input
preservation and results bit-for-bit. A is a noinline restrict native loop;
B includes the issued library call, internal input snapshots, private
allocations, FP scopes, computation, publication, status and destruction.
No caller allocations, file I/O or ATen dispatcher timed. The native loop
does **not** implement a general checked alias/failure contract. Eight
alternating AB/BA pairs per shape; both arms met the predeclared 1 ms floor
and max/min <=1.20. All paired B/A >=1.05. No samples discarded.

| Shape | Calls/batch | A median ns/call | B median ns/call | Median paired B/A |
|---|---:|---:|---:|---:|
| 1×1×16×16 | 131072 | 26.13 | 979.11 | 37.49 |
| 2×8×64×64 | 512 | 7181.93 | 177195.77 | 24.62 |

Both disassemblies include packed subps/mulps. A keeps the difference
in registers while the source region produces a private immutable result
between sites. Separate strace -c diagnostics for the entire process:
24,972 brk, 63 mmap, 12 munmap. Raising MALLOC_TRIM_THRESHOLD_ alone to
8388608 produced 16,707 mmap and 16,656 munmap; the large B median in an
untraced diagnostic was 201.45 µs. Setting **both** that and
MALLOC_MMAP_THRESHOLD_ to 8388608 for one process reduced counts to
16/53/2 (brk/mmap/munmap); untraced large B median 43.29 µs, small B
982 ns. These were exploratory processes, not paired compiler alternatives;
no speedup claim. Do **not** install a process-wide allocator policy.
Investigate compiler-owned liveness and materialization first. Local raw
records under benchmark_reports/mse-independent-20261212/.
