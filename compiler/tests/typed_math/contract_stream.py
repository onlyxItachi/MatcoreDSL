"""Compare the linked default and interchanged schedules of a single authenticated program."""
from pathlib import Path
import re
import shutil

import carry_reductions as carry
import iterate
import iterate_contract
import reuse
import scalar
import unroll_iterate

b1 = scalar.b1
check = b1.require
STEPS = {7: iterate_contract.contract(3, 0, 1), 9: iterate_contract.contract(3, 1, 0)}
PROJECTION = {3: str(0x010003020A)}
STDOUT = "contract stream oracle passed\n"


def order(receipt, streamed):
    bundle = receipt[0]
    scf = (bundle / "tensor.ll.scheduled.mlir").read_text()
    for module in ("tensor.ll", "math.ll"):
        ir = (bundle / module).read_text()
        unroll_iterate.dispatch(ir, STEPS, PROJECTION)
        projection = carry.body(ir, "__mdsl_tensor_body_" + PROJECTION[3], llvm=True)
        ops = re.findall(r"(%[\w.-]+) = f(\w+) float (%[\w.-]+), (%[\w.-]+)", projection)
        check([op[1] for op in ops] == ["mul", "add"] and ops[1][3] == ops[0][0] and
              f"store float {ops[1][0]}," in projection, "projection product disconnected")
    # Match the actual subscripts, not just loop counts. Free dimensions
    # are always in mathematical lhs/rhs order; K remains increasing.
    for site, recipe in {**PROJECTION, **STEPS}.items():
        body = carry.body(scf, "__mdsl_tensor_body_" + recipe)
        loops = re.findall(r"scf\.for (%\w+) = %c0 to %\w+ step %c1 \{", body)
        check(len(loops) == 7, f"missing rank-3 initialization or product loops at {site}")
        a, b, inner, last = loops[-4:]
        k, j = (inner, last) if streamed else (last, inner)
        lhs, rhs = {3: ([k, a], [b, k, j]), 7: ([a, k], [k, b, j]),
                    9: ([a, b, k], [k, j])}[site]
        reads = re.findall(r"(%\w+) = memref\.load (%\w+)\[([^]]+)\]", body)
        check([r[2].split(", ") for r in reads] == [lhs, rhs, [a, b, j]],
              f"wrong axes at {site}: {reads}")
        x, y, acc = reads
        zero = re.search(r"(%\w+) = arith\.constant 0\.000000e\+00 : f32", body)
        product = re.search(rf"(%\w+) = arith\.mulf {x[0]}, {y[0]} : f32", body)
        total = product and re.search(rf"(%\w+) = arith\.addf {acc[0]}, {product[1]} : f32", body)
        stores = re.findall(r"memref\.store (%\w+), (%\w+)\[([^]]+)\]", body)
        check(zero and total and stores == [(zero[1], acc[1], ", ".join(loops[:3])),
                                             (total[1], acc[1], acc[2])],
              f"lost the ordered +0/mul/add state at {site}")


def compare(driver, root, sdk, sanitized):
    src = reuse.comparison_source(root, "contract_stream_user.mdsl")
    caller = src.with_suffix(".cpp")
    for path in (src.with_suffix(".h"), caller, src.parent / "strict_oracle.h"):
        shutil.copyfile(scalar.HERE / path.name, path)
    producer = (scalar.HERE / src.name).read_text()
    src.write_text(producer if sdk else producer + "\n" + caller.read_text())
    records = []
    for mode in ("none", "stream-columns"):
        out = root / mode / ("libstation.so" if sdk else "station")
        out.parent.mkdir()
        flags = ["--shared-region"] if sdk else []
        b1.cmd([driver, src, *scalar.FLAGS, "--optimization", mode, *flags, "-o", out])
        streamed = mode == "stream-columns"
        if sdk:
            receipt = iterate.shared_caller(out, caller, sdk, STEPS, sanitized, region="pipeline",
                                            stdout=STDOUT, other=PROJECTION, streamed=streamed)
        else:
            check(b1.cmd([out]) == STDOUT, "station comparison")
            receipt = iterate.artifacts(out, sdk, STEPS, sanitized, other=PROJECTION, streamed=streamed)
        order(receipt, streamed)
        records.append(receipt)
    carry.matched_stages(*records, [carry.GENERAL], general_schedule="stream-columns-v1")
    check(records[0][1]["object_sha256"] != records[1][1]["object_sha256"], "unchanged object")
    if not sdk:
        out = root / "refused"
        for label, text, extra, diagnostic in (
                ("last", producer.replace("<0, 1>", "<0, 2>"), [], "free final RHS axis"),
                ("right", producer.replace("<2, 0>", "<2, 1>"), [], "free final RHS axis"),
                ("borrow", producer, ["--borrow-inputs"], "requires"),
                ("retire", producer, ["--retire-temporaries"], "requires"),
                ("mapped", producer, ["--mapped-sum-input-order"], "requires")):
            # A legal mathematical contraction can still be unschedulable.
            # Check the complete plan, not just the first eligible step.
            variant = src.with_name(label + ".mdsl")
            variant.write_text(text + "\n" + caller.read_text())
            b1.cmd([driver, variant, *scalar.FLAGS, "--optimization", "stream-columns",
                    *extra, "-o", out], refuse=diagnostic)
            check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(),
                  "incompatible traversal issued an artifact")


def main():
    driver, root, sdk = scalar.producer("contract_stream")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    compare(driver, root, sdk, sanitized)
    iterate_contract.sweep(driver, root, sdk, sanitized, iterate.artifacts, streamed=True)
    print("strict contraction stream and checked traversal passed")


if __name__ == "__main__":
    main()
