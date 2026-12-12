#!/usr/bin/env python3
"""Independent typed mathematical programs against strict external C++ oracles."""
import hashlib
import re
from pathlib import Path

import scalar

b1 = scalar.b1


def artifacts(exe, case, sdk):
    bundle = Path(str(exe) + ".mdslc-private")
    record = b1.fields(bundle / "source-pattern.manifest")
    prefix, _, _ = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")
    binding = (b"matcore-source-mlir-native-general-tensor-binding-v1", (prefix + "\n").encode())
    identity = hashlib.sha256(b"".join(str(len(p)).encode() + b":" + p for p in binding)).hexdigest()
    soname = record["candidate_soname"]
    check = b1.require
    check(record["binding_sha256"] == identity and soname == "libmdslc-pattern-" + identity + ".so"
          and record["manifest_authority"] == "inspection_only_never_imported", "wrong closure")
    stages = set()
    for i in range(int(record["stage_count"])):
        name = record[f"stage_{i}_name"]
        check(name not in stages and record[f"stage_{i}_sha256"] == b1.sha(bundle / name), "stage " + name)
        stages.add(name)
    check({"tensor.ll", "tensor.ll.manifest", "tensor.ll.structured.mlir", "tensor.ll.sites.txt",
           "tensor.ll.scheduled.mlir", "region.executable.mlir", "region.control.ll"} <= stages, "missing stages")
    for key, name in (("llvm_sha256", "math.ll"), ("object_sha256", "math.o"), ("dso_sha256", soname)):
        check(record[key] == b1.sha(bundle / name), "stale " + key)
    sites = [(int(a), b) for a, b in re.findall(r"frontier=(\d+) signature=(\d+)",
                                               (bundle / "tensor.ll.sites.txt").read_text())]
    expected = {"energy": [3, 7, 8, 9, 10, 11], "fit": [4, 5, 6, 7, 8, 9, 10, 13],
                "reindex": [4, 5, 8, 9], "select": [5, 6, 9, 12, 15, 18, 21, 24]}[case]
    check(sorted(x for x, _ in sites) == expected, "lost or extra frontier")
    ir = (bundle / "tensor.ll").read_text()
    payload = (bundle / "tensor.ll.structured.mlir").read_text()
    control = (bundle / "region.executable.mlir").read_text()
    for _, spec in sites:
        check("@__mdsl_native_checked_tensor_" + spec in control and
              "func.func @__mdsl_tensor_body_" + spec in payload and
              "call void @__mdsl_tensor_body_" + spec in ir, "disconnected body " + spec)
    if case == "select":
        expected_specs = {5: "1026", 6: "1026", **{9+3*i: str(0x04040f + (i << 24)) for i in range(6)}}
        check(dict(sites) == expected_specs and payload.count("arith.select ") == 6 and
              all(payload.count("arith.cmpf " + op + ",") == 1
                  for op in ("olt", "ole", "oeq", "une", "ogt", "oge")) and
              not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf)\b", ir),
              "selection predicate or FP permission drift")
    elif case == "reindex":
        check(dict(sites) == {4: "17196647949", 5: "132622", 8: "262670", 9: "4345299981"} and
              payload.count("linalg.transpose") == 2 and payload.count("linalg.copy") == 2 and
              payload.count("memref.collapse_shape") == 4 and
              not re.search(r"\b(fadd|fsub|fmul|fdiv|fcmp|fpext|fptrunc)\b", ir),
              "wrong reindex axes, reshape, or arithmetic on opaque payloads")
    else:
        check("linalg.generic" in payload and '"reduction"' in payload and "math.sqrt" in payload
              and "@llvm.sqrt.f32" in ir and not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf)\b", ir),
              "wrong math or permissions")
    check([n for n in b1.needed(exe) if n.startswith("libmdslc-pattern-")] == [soname] and
          b1.STOCK not in b1.needed(exe), "wrong candidate")
    host = b1.calls(b1.objdump(exe))
    public = b1.reachable(host, [n for n in host if n.startswith("_Z8pipeline") and "." not in n])
    methods = [s.removesuffix("@plt") for s in public if "SessionAbiV212strictTensorE" in s]
    linked = b1.calls(b1.objdump(bundle / soname))
    leaf = "__matcore_strict_tensor_v2"
    check(len(methods) == 1 and leaf in b1.reachable(linked, methods), "missing actual tensor call path")
    if record["address_sanitizer"] != "off":
        reaches = {s.removesuffix("@plt") for s in b1.reachable(linked, [leaf])}
        check({"__asan_report_load4", "__asan_report_store4"} <= reaches, "uninstrumented tensor arithmetic")
    if sdk:
        loaded = b1.cmd(["ldd", exe])
        for dep, owner in ((soname, bundle), ("libmatcore_runtime.so.0", sdk)):
            found = re.search(r"^\s*" + re.escape(dep) + r" => (.+?) \(0x", loaded, re.M)
            check(found and Path(found[1]).resolve(strict=True).is_relative_to(owner), "wrong " + dep)


def extent_case(driver, root):
    # Matrix-only graphs must not require GEMV to import a dimension getter.
    source = root / "extent.mdsl"
    exe = root / "extent"
    source.write_text(scalar.PRE + """MATCORE_REGION m::Result pipeline(m::Storage A,m::Storage B,m::Storage Out) noexcept {
  auto a=m::read(A,1,2);
  auto w=m::extent(a,1);
  auto b=m::read(B,w,1);
  auto y=m::gemm(a,b,m::Numerics::strict_f32);
  m::publish(y,Out);
  return m::complete();
}
int main(){
  float x[]={2,3}, y[]={4,5}, z=0;
  return !pipeline({x,1,2,2},{y,2,1,2},{&z,1,1,1,m::Access::read_write}) || z!=23;
}
""")
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.cmd([exe])


def reshape_roundtrip(driver, root):
    source = root / "roundtrip.mdsl"
    output = root / "roundtrip"
    source.write_text(scalar.PRE + """using Vec=m::tensor_view<float,1>;
using High=m::tensor_view<float,8>;
MATCORE_REGION m::Result pipeline(Vec Input,High Layout,Vec Out,float k) noexcept {
  auto x=m::read(Input,6);
  auto layout=m::read(Layout,1,1,2,1,1,3,1,1);
  auto y=m::mul(x,k,m::Numerics::strict_f32);
  auto z=m::add(y,k,m::Numerics::strict_f32);
  auto a=m::reshape_like(z,layout,m::Numerics::strict_f32);
  auto b=m::reshape_like(a,x,m::Numerics::strict_f32);
  auto c=m::reshape_like(b,b,m::Numerics::strict_f32);
  m::publish(c,Out);
  return m::complete();
}
int main() {
  float x[]={0,-1,4,-5,1,2}, out[6]={};
  High h{x,{1,1,2,1,1,3,1,1},5};
  Vec src{x,{6},6},dst{out,{6},6,m::Access::read_write};
  auto bad=pipeline(src,h,dst,2);
  if(bad || bad.failed_frontier()!=2 || bad.publication_count()) return 1;
  h.capacity_elements=6;
  if(!pipeline(src,h,dst,2)) return 2;
  for(int i=0;i<6;++i) if(out[i]!=2*x[i]+2) return 3;
}
""")
    b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "reuse-last-use", "-o", output])
    b1.cmd([output])
    receipt = b1.fields(Path(str(output) + ".mdslc-private") / "source-pattern.manifest")
    b1.require(receipt["reuse_lhs_frontiers"] == "4", "consumed a later shape-only input")


def select_repeated(driver, root):
    # An ordinary floating-point min/max rewrite can lose these payloads.
    source = root / "self.mdsl"
    exe = root / "self"
    source.write_text(scalar.PRE + """MATCORE_REGION m::Result pipeline(V X,V Y,V Out) noexcept {
  auto x=m::read(X,4);
  auto y=m::read(Y,4);
  auto value=m::select_cmp<m::Predicate::less>(x,y,x,y,m::Numerics::strict_f32);
  auto result=m::select_cmp<m::Predicate::not_equal>(value,value,value,value,m::Numerics::strict_f32);
  m::publish(result,Out);
  return m::complete();
}
#include <bit>
int main() {
  float x[]={0.f,-0.f,0.5f,-3.f}, y[]={-0.f,0.f,std::bit_cast<float>(0x7f812345u),6.f};
  if(!pipeline({x,{4},4},{y,{4},4},{x,{4},4,m::Access::read_write})) return 1;
  unsigned expected[]={0x80000000u,0,0x7f812345u,0xc0400000u};
  for(int i=0;i<4;++i) if(std::bit_cast<unsigned>(x[i])!=expected[i]) return 2;
}
""")
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.cmd([exe])


def main():
    driver, root, sdk = scalar.producer("general")
    extent_case(driver, root)
    reshape_roundtrip(driver, root)
    reindex = root / "reindex"
    b1.cmd([driver, scalar.HERE / "general_unseen_reindex.mdsl", *scalar.FLAGS, "-o", reindex])
    b1.require(b1.cmd([reindex]) == "reindex oracle passed\n", "reindex failure")
    artifacts(reindex, "reindex", sdk)
    select = root / "select"
    b1.cmd([driver, scalar.HERE / "general_unseen_select.mdsl", *scalar.FLAGS, "-o", select])
    b1.require(b1.cmd([select]) == "select oracle passed\n", "selection failure")
    artifacts(select, "select", sdk)
    select_repeated(driver, root)
    bound = root / "bound"
    b1.cmd([driver, scalar.HERE / "general_bound.mdsl", *scalar.FLAGS, "-o", bound])
    b1.require(b1.cmd([bound]) == "bound oracle passed\n", "rank eight and repeated-signature sites")
    for case in ("energy", "fit"):
        source = root / (case + ".mdsl")
        exe = root / case
        stem = "general_unseen_" + case
        source.write_text("".join((scalar.HERE / path).read_text() for path in
                                  (stem + ".mdsl", "strict_oracle.h", stem + "_oracle.h")))
        b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
        b1.require(b1.cmd([exe]) == case + " oracle passed\n", "failed: " + case)
        artifacts(exe, case, sdk)
        print(case, "passed", flush=True)


if __name__ == "__main__":
    main()
