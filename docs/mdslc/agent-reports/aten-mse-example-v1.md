# Optional ATen MSE source port — implementation handoff

The external example under [compiler/examples/aten_mse](../../../compiler/examples/aten_mse/README.md)
targets **unreduced** MSE rather than the default mean. The two arithmetic
steps are visible as ordinary MDSLC operations. No ATen registration,
dispatcher rewrite, fallback, dependency installation or compiler default
change is part of the example. The driver and shared-artifact issuance belong
to the integration owner.

Read-only checks on 2026-12-12 found an existing CPU wheel reporting
`2.12.0+cpu` and git `7661cd9c6b841b62b7f411aa52ec51f05457263b`.
The generated C++ schema header and exported `at::_ops::mse_loss::call`
symbol are present. The CPU library's dynamic dependencies resolved locally.
The upstream revision (not the local PyTorch checkout's different HEAD)
was inspected by immutable git object and against upstream PyTorch. See the
example README for physical schema, branch and kernel source lines. The
inspected git blob IDs were:

- `native_functions.yaml`: `9e39eda0368fe01b747f61a33454881d72ec3430`
- `Loss.cpp`: `d12ead20e2fb3171dc805c38596578281b8ff0ef`
- `cpu/BinaryOpsKernel.cpp`: `24ab7e93b7202a3f921b1eec8009f893bbec79d4`

The host includes five three-way comparisons (actual ATen, issued region,
separately rounded f32 oracle) and nine contract refusals. These are test
definitions, not results. No compile, execution or benchmark was performed
by the example author; central checks must establish linkage, ownership and
numerical results. Any timing must account for the initialized functional
destination and private snapshots, rather than reporting a kernel-only cost.
