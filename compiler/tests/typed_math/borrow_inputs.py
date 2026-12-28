#!/usr/bin/env python3
"""Ordered loans in executable control and independently linked shared regions."""
import os
from pathlib import Path
import re
import shutil

import mapped_input
import reuse
import scalar
import shared

b1 = scalar.b1
check = b1.require
FLAG = "--borrow-inputs"
KEY = "borrowed_tensor_reads"
RANKS = {1: 3, 2: 3, 8: 2, 9: 2, 10: 2, 13: 1}


def inspect(output, fused, baseline=None):
    # f5 spans a MAY-alias publication; it must keep its original snapshot.
    # A fused sum still consumes the inputs after its producer's guard.
    expected = "1:4,2:4,8:12,9:12,10:12,13:16" if fused else "1:3,2:3,8:12,9:12,10:12,13:15"
    masks = {3: 3, 11: 1, 12: 13, 15: 2}
    if fused:
        masks.update({4: 3, 16: 2})
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    check(record["optimization"] == ("fuse-map-sum" if fused else "none") and
          record.get("fused_map_frontiers") == ("3,15" if fused else None) and
          "retired_tensor_handles" not in record and
          record["manifest_authority"] == "inspection_only_never_imported", "unexpected policy")
    if baseline:
        check(record.get(KEY) == expected and f"{KEY}={expected}" in prefix.splitlines(),
              "unbound or wrong read:final-use schedule: " + str(record.get(KEY)))
    else:
        check(KEY not in record, "unrequested borrowing")
    stages = {record[f"stage_{i}_name"]: record[f"stage_{i}_sha256"]
              for i in range(int(record["stage_count"]))}
    for name in ("region.control.ll", "region.executable.mlir", "tensor.ll.sites.txt", "tensor.ll", "math.ll"):
        check(stages[name] == b1.sha(bundle / name), "incorrect stage: " + name)
    check(record["object_sha256"] == b1.sha(bundle / "math.o"), "stale object")
    tensor = (bundle / "tensor.ll").read_text()
    check(not re.search(r"\b(?:fmuladd|fma|fast|reassoc|afn|contract|nnan|nsz|ninf|arcp)\b", tensor),
          "relaxed tensor math")

    # Compare the actual calls, not the lifetime list. In particular guard
    # and reduction must agree about which of their two inputs are borrowed.
    graph = (bundle / "region.executable.mlir").read_text()
    ir = (bundle / "region.control.ll").read_text()
    calls = re.findall(r"\bcall (?:ptr|i32|void) @__mdsl_native_(\w+)\(([^)]*)\)", ir)
    typed = re.findall(r"\bcall @__mdsl_native_(\w+)\(", graph)
    check(len(typed) == len(calls) == 20 and graph.count("cf.cond_br ") == ir.count("br i1 ") == 19 and
          calls[4][0] == "read_v1" and calls[-1][0] == "complete_v1", "missing guards, snapshot or exit")
    if baseline:
        base, original = baseline
        check(base["source_context_sha256"] == record["source_context_sha256"] and
              all(base[k] != record[k] for k in ("binding_sha256", "region_derivation_sha256")) and
              base["llvm_sha256"] == record["llvm_sha256"] == stages["math.ll"],
              "loan policy missing from binding or changed arithmetic")
        expected_calls = []
        for f, (name, args) in enumerate(original, 1):
            if f in RANKS:
                name = f"borrow_rank{RANKS[f]}_v1"
            if f in masks:
                name += f"_borrow_{masks[f]}"
            expected_calls.append((name, args))
        check(calls == expected_calls, f"wrong borrower calls or operands: {calls} != {expected_calls}")
    else:
        check(all("borrow" not in name for name, _ in calls), "unsolicited loan shim")
    for f, (name, args) in enumerate(calls, 1):
        check(args.split(", ")[1] == f"i64 {f}" and
              typed[f-1] == ("checked_" + name if name.startswith("tensor_") else name),
              f"wrong frontier or typed application at {f}: {name}")

    host = b1.calls(b1.objdump(output))
    needed = b1.needed(output)
    soname = record["candidate_soname"]
    if fused:  # the separately linked --shared-region pair
        receipt = b1.fields(bundle / "shared-region.manifest")
        exports = b1.cmd(["nm", "-D", "--defined-only", output])
        entries = [receipt["entry"]]
        check(receipt["library_sha256"] == b1.sha(output) and entries[0] in exports and
              receipt["source_candidate_sha256"] == record["dso_sha256"] and
              not any(s in exports for s in ("__mdsl_native_", "SessionAbi", "ReadLoan")),
              "wrong shared binding or exported private ABI")
    else:
        entries = [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
    linked = b1.reachable(host, entries)
    check(len(entries) == 1 and [n for n in needed if n.startswith("libmdslc-pattern-")] ==
          ([] if fused else [soname]) and b1.STOCK not in needed, "wrong owning artifact")
    for name, _ in calls:
        check("__mdsl_native_" + name in linked, "unreachable linked shim: " + name)
    return record, calls


def refusals(driver, root, source):
    def deny(path, flags, reason="borrow-inputs"):
        out = root / ("librefused.so" if "--shared-region" in flags else "refused")
        b1.cmd([driver, path, *flags, FLAG, "-o", out], refuse=reason)
        check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(),
              "published output for a refused loan request")

    for flags in (["--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict"],
                  scalar.FLAGS[:-2], [*scalar.FLAGS[:-1], "generated-strict-avx2"],
                  [*scalar.FLAGS, "-c"], [*scalar.FLAGS, FLAG], [*scalar.FLAGS, "--retire-temporaries"],
                  [*scalar.FLAGS, "--native-shims", "optimized"], [*scalar.FLAGS, "--gemm-output-tiles", "2,3"],
                  [*scalar.FLAGS, "--optimization", "fuse-map-chain"],
                  [*scalar.FLAGS, "--optimization", "fuse-map-chain", mapped_input.FLAG],
                  [*scalar.FLAGS, "--optimization", "carry-reductions"],
                  [*scalar.FLAGS, "--optimization", "reuse-last-use"],
                  [*scalar.FLAGS, "--optimization", "project-broadcast"]):
        deny(source, flags)
    # The masked product only has a full sum. A loan cannot make
    # a non-existent non-final reduction axis schedulable.
    deny(scalar.HERE / "borrow_masks.mdsl", [*scalar.FLAGS, "--optimization", "fuse-map-sum",
                                              mapped_input.FLAG], "non-final axis")
    # Neither an early use nor a scalar destination permits a loan to
    # span a publication. Run the admitted control with actual overlap.
    old = root / "scalar-barrier.mdsl"
    old.write_text(scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,S In,S Out,V Y) noexcept {
  auto x=m::read(X,2);
  auto v=m::read(In);
  auto y=m::sub(x,v,m::Numerics::strict_f32);
  m::publish(v,Out);
  auto z=m::sub(x,y,m::Numerics::strict_f32);
  m::publish(z,Y);
  return m::complete();
}
int main() {
  float data[]={5,7,3};
  auto rw=m::Access::read_write;
  auto r=pipeline({data,{2},2},{data+2,1},{data+1,1,rw},{data,{2},2,rw});
  return !r || data[0]!=3 || data[1]!=3;
}
""")
    exe = root / "barrier"
    b1.cmd([driver, old, *scalar.FLAGS, "-o", exe])
    b1.cmd([exe])
    deny(old, scalar.FLAGS)

    # X also feeds a dimension getter, not a loan-aware tensor adapter.
    # Y has a single checked arithmetic use before the overlapping write.
    shape = root / "read-dimension.mdsl"
    shape.write_text(scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,V Y,V Out) noexcept {
  auto x=m::read(X,3);
  auto n=m::extent(x,0);
  auto y=m::read(Y,n);
  auto z=m::sub(x,y,m::Numerics::strict_f32);
  m::publish(z,Out);
  return m::complete();
}
int main() {
  float a[]={5,2,8,3};
  auto r=pipeline({a,{3},3},{a+1,{3},3},{a,{3},3,m::Access::read_write});
  return !r || a[0]!=3 || a[1]!=-6 || a[2]!=5 || a[3]!=3;
}
""")
    exe = root / "read-dimension"
    b1.cmd([driver, shape, *scalar.FLAGS, FLAG, "-o", exe])
    check(reuse.checked_binding(exe).get(KEY) == "2:3", "unrecognized extra use was borrowed")
    b1.cmd([exe])
    # A vector sum alone uses the older fixed kit, not general math.
    deny(scalar.HERE / "vector_sum.mdsl", [*scalar.FLAGS, "--shared-region"])
    deny(scalar.HERE / "map_sum.mdsl", [*scalar.FLAGS, "--shared-region", "--optimization", "fuse-map-sum"])


def masks(driver, root, sdk):
    exe = root / "same-recipe"
    b1.cmd([driver, scalar.HERE / "borrow_masks.mdsl", *scalar.FLAGS, FLAG,
            "--optimization", "fuse-map-sum", "-o", exe])
    b1.cmd([exe])
    record = reuse.checked_binding(exe)
    bundle = Path(str(exe) + ".mdslc-private")
    control = (bundle / "region.control.ll").read_text()
    check(record.get(KEY) == "1:6" and record["region_control_llvm_sha256"] == b1.sha(bundle / "region.control.ll"),
          "mapped loan did not reach f6")
    names = re.findall(r"\bcall (?:ptr|i32|void) @__mdsl_native_(\w+)\(", control)
    check(len(names) == 8 and names[0] == "borrow_rank1_v1" and names[3].startswith("tensor_") and
          "borrow" not in names[3] and names[1] == names[3] + "_borrow_3" and
          names[2] == names[3] + "_borrow_2" and names[4] == "check_map_v1_borrow_2" and
          names[5].endswith("_borrow_2"), "operand bindings collapsed by recipe: " + str(names))
    dso = bundle / record["candidate_soname"]
    private = b1.cmd(["nm", "-D", "--defined-only", dso])
    check(all(method in private for method in ("borrowRanked", "borrowE", "strictTensorInputs", "checkMapInputs")),
          "missing issued input adapter")
    shared.check_owners(exe, sdk, [dso])


def scalar_parameter(driver, root):
    # A rank-four loan supplies the tensor, not the scalar-RHS position.
    # Its results must not become writes to X prior to publication.
    source = root / "centered.mdsl"
    source.write_text(scalar.PRE + """
using T=m::tensor_view<float,4>;
MATCORE_REGION m::Result pipeline(T X,float center,S Out,m::Shape k) noexcept {
  auto x=m::read(X,1,2,2,k);
  auto y=m::sub(x,center,m::Numerics::strict_f32);
  auto total=m::sum(y,m::Numerics::strict_f32);
  m::publish(total,Out);
  return m::complete();
}
int main() {
  float v[]={1,3,5,7,9,11,13,15};
  auto r=pipeline({v,{1,2,2,2},8},2.5f,{v+2,1,m::Access::read_write},2);
  if(!r || r.completed_frontier()!=5 || r.completed_effect_frontier()!=4) return 1;
  for(int i=0;i<8;++i) if(v[i]!=(i==2 ? 44 : 2*i+1)) return 2;
  return 0;
}
""")
    exe = root / "centered"
    b1.cmd([driver, source, *scalar.FLAGS, FLAG, "-o", exe])
    check(reuse.checked_binding(exe).get(KEY) == "1:2", "rank-four scalar map loan")
    b1.cmd([exe])


def main():
    driver, root, sdk = scalar.producer("borrow-inputs")
    masks(driver, root, sdk)
    scalar_parameter(driver, root)
    producer = scalar.HERE / "borrow_inputs.mdsl"
    caller = producer.with_suffix(".cpp")
    source = reuse.comparison_source(root, "frame.mdsl")
    for header in ("borrow_inputs.h", "strict_oracle.h"):
        shutil.copyfile(scalar.HERE / header, source.parent / header)
    source.write_text(producer.read_text() + "\n" + caller.read_text())
    refusals(driver, root, source)
    expected = "borrow input oracle passed\n"
    control = None
    for label, flags in (("original", []), ("loaned", [FLAG])):
        exe = root / label
        b1.cmd([driver, source, *scalar.FLAGS, *flags, "-o", exe])
        check(b1.cmd([exe]) == expected, label + " oracle")
        control = inspect(exe, False, control)

    include = sdk / "include" if sdk else scalar.HERE.parents[1] / "include"
    clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
             "-ffp-contract=off", "-fno-fast-math", "-I", include]
    if b1.producer_sanitized(b1.cmd([driver, "--version"])):
        clang.append("-fsanitize=address,undefined")
    obj = root / "caller.o"
    b1.cmd([*clang, "-c", caller, "-o", obj])
    controls = {}
    for label, flags in (("fused", []), ("combined", [FLAG]),
                         ("input", [mapped_input.FLAG]), ("both", [mapped_input.FLAG, FLAG])):
        folder = root / label
        folder.mkdir()
        lib = folder / "libframe.so"
        app = folder / "caller"
        b1.cmd([driver, producer, *scalar.FLAGS, "--optimization", "fuse-map-sum", *flags,
                "--shared-region", "-o", lib])
        b1.cmd([*clang, obj, lib, "-Xlinker", "-rpath", "-Xlinker", folder, "-o", app])
        shared.check_owners(app, sdk, [lib])
        check(b1.cmd([app]) == expected, label + " shared oracle")
        ordered, loan = mapped_input.FLAG in flags, FLAG in flags
        result = inspect(lib, True, controls.get((ordered, False)))
        record = result[0]
        mapped_input.inspect(lib, record, {4: (1, range(3))}, enabled=ordered)
        if ordered:
            prior = controls[False, loan][0]
            for key in ("source_context_sha256", "region_structured_sha256",
                        "region_control_llvm_sha256", "fused_map_frontiers", KEY):
                check(prior.get(key) == record.get(key), "changing traversal changed " + key)
            for key in ("binding_sha256", "region_derivation_sha256", "llvm_sha256"):
                check(prior[key] != record[key], "unbound traversal: " + key)
        controls[ordered, loan] = result
    print("Ordered input loans: executable and external shared caller passed")


if __name__ == "__main__":
    main()
