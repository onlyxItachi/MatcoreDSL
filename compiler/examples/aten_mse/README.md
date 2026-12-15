# Optional ATen CPU experiment: unreduced MSE

This is a source-level port of the mathematical body of one ATen operation.
The standalone C++ host calls both the compiler-issued region and the real
`at::mse_loss(input, target, at::Reduction::None)` dispatcher entry on the
same tensors. The region itself uses only MDSLC `sub`, `mul` and ordered
storage operations. No PyTorch source is modified. This is not dispatcher
registration, automatic ATen capture, training support or a new dependency
of the compiler.

## Reference and pin

Linux x86-64, PyTorch `2.12.0+cpu`, upstream commit
`7661cd9c6b841b62b7f411aa52ec51f05457263b`. Check the wheel's `version.py`
for both the build suffix and the commit; the C++ header version check alone
cannot establish either, nor can it authenticate the libraries loaded.

- [Schema and CPU dispatch](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/native_functions.yaml#L11947-L11959):
  the default is **Mean**, not the operation tested here.
- [Output shape](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/Loss.cpp#L90-L99)
  and [implementation](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/Loss.cpp#L128-L145):
  the None branch invokes the stub without a subsequent reduction.
- [CPU kernel](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp#L1021-L1034)
  and [registration](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp#L1509):
  both scalar and vector expressions subtract, then square that difference.

## Comparison contract

The caller supplies ordinary live inference tensors without custom dispatch,
autocast, forward AD or concurrent mutation. The adapter checks that both
tensors are defined, CPU, unnamed, dense strided, contiguous, rank four,
strictly equal in shape, f32 and not tracking gradients. The operands can be
the same tensor or overlap with a nonzero storage offset. The output is a
fresh initialized CPU allocation. The mutable pointer type of the MDSLC view
does not grant write access to the two read-only inputs.

The sample refuses unsupported requests **before** acquiring input data
pointers, allocating output or entering MDSLC. There is no fallback. A
failed region is an error, not a request to rerun the operation in ATen.
The host compares both outputs to separately rounded scalar f32 operations
under the default FP environment, bitwise except for NaN payload/sign. It
checks input preservation, shape, ownership and the publication prefix.
The test set includes ordinary and exceptional values, subnormal results,
empty dimensions, same-input and shifted aliases, and refusals for undefined
and Meta tensors, wrong dtype, transposed layout, rank, broadcastable shape,
gradients, Mean and Sum.

## Separate host

Build the producer with the authenticated single-TU MLIR-native,
generated-strict route and keep its matched private dependencies. Compile
the external host separately. From the repository root, with `torch_root`
pointing to the pinned wheel's `torch` directory and `build_dir` an existing
build directory:

```sh
mdslc-region compiler/examples/aten_mse/producer.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict --shared-region -o "$build_dir/libmse.so"
/usr/bin/clang++-21 -std=c++20 -O2 -fno-fast-math -ffp-contract=off -frounding-math \
  -D_GLIBCXX_USE_CXX11_ABI=1 -Icompiler/include \
  -isystem "$torch_root/include" -isystem "$torch_root/include/torch/csrc/api/include" \
  -c compiler/examples/aten_mse/consumer.cpp -o "$build_dir/aten-mse-consumer.o"
/usr/bin/clang++-21 "$build_dir/aten-mse-consumer.o" \
  -L"$build_dir" -Wl,-rpath,"$build_dir" -lmse \
  -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" -ltorch -ltorch_cpu -lc10 \
  -o "$build_dir/aten-mse"
"$build_dir/aten-mse"
```

Use absolute paths for both variables and the matching public MDSLC header.
Only the issued producer library supplies the region and result ABI. Do not
substitute a stock candidate library or manually link a detached region
object. The comparison is a correctness check, not a timing result.
