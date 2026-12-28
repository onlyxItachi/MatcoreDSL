#!/usr/bin/env python3
"""Last-use eligibility, source/ELF binding and an independent shared MSE caller."""
import hashlib
import os
from pathlib import Path
import re

import scalar
import closure
import projection

b1 = scalar.b1
OPT = ["--optimization", "reuse-last-use"]
FLAGS = [*scalar.FLAGS, *OPT]
COMPOSE = [*scalar.FLAGS, "--optimization", "project-then-reuse"]


def comparison_source(root, name):
    # Admission binds directory status, including mtime. Keep generated
    # outputs and their staging directories outside the sealed input tree.
    inputs = root / "inputs"
    inputs.mkdir()
    return inputs / name


def checked_binding(output):
    bundle = Path(str(output) + ".mdslc-private")
    path = bundle / "source-pattern.manifest"
    record = b1.fields(path)
    prefix = path.read_text().partition("\nbinding_sha256=")[0]
    context = record["source_context_sha256"]
    b1.require(re.fullmatch(r"sha256:[0-9a-f]{64}", context) and
               "source_context_sha256=" + context in prefix.splitlines(), "unbound source context")
    parts = (b"matcore-source-mlir-native-general-tensor-binding-v1", (prefix + "\n").encode())
    identity = hashlib.sha256(b"".join(str(len(s)).encode() + b":" + s for s in parts)).hexdigest()
    b1.require(record["binding_sha256"] == identity and
               record["candidate_soname"] == "libmdslc-pattern-" + identity + ".so", "source identity")
    b1.require(b1.sha(bundle / record["candidate_soname"]) == record["dso_sha256"], "candidate SHA mismatch")
    return record


def inspect(output, expected, *, shared=False, projected=()):
    bundle = Path(str(output) + ".mdslc-private")
    record = checked_binding(output)
    taken = [f for f, suffix in expected.items() if suffix]
    check = b1.require
    policy = "project-then-reuse" if projected else ("reuse-last-use" if taken else "none")
    check(record["optimization"] == policy and
          record.get("reuse_lhs_frontiers", "") == ",".join(map(str, taken)), "incorrect source binding")
    sites = {}
    control = (bundle / "region.executable.mlir").read_text()
    ir = (bundle / "tensor.ll").read_text()
    for line in (bundle / "tensor.ll.sites.txt").read_text().splitlines():
        m = re.fullmatch(r"frontier=(\d+) signature=(\d+)(_lhs|_self)?", line)
        check(m and int(m[1]) not in sites, "malformed or duplicate tensor site: " + line)
        suffix = m[3] or ""
        sites[int(m[1])] = suffix
        symbol = m[2] + suffix
        check("call @__mdsl_native_checked_tensor_" + symbol + "(" in control and
              ("call " + ("float" if 16 <= int(m[2]) <= 19 else "void") +
               " @__mdsl_tensor_body_" + symbol + "(") in ir, "missing issued body " + symbol)
    check(sites == expected, f"incorrect freshness/consumption: {sites} != {expected}")
    if shared:
        receipt = b1.fields(bundle / "shared-region.manifest")
        public = b1.cmd(["nm", "-D", "--defined-only", output])
        check(receipt["library_sha256"] == b1.sha(output) and receipt["source_candidate_sha256"] == record["dso_sha256"]
              and receipt["entry"] in public and "SessionAbi" not in public and "__matcore" not in public,
              "shared entry, library binding or export leak")
    host = b1.calls(b1.objdump(output))
    entries = [receipt["entry"]] if shared else [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
    imports = b1.reachable(host, entries)
    consumed = [s.removesuffix("@plt") for s in imports if "SessionAbiV213consumeTensorE" in s]
    fresh = [s.removesuffix("@plt") for s in imports if "SessionAbiV212strictTensorE" in s]
    check(bool(consumed) == bool(taken) and bool(fresh) == ("" in expected.values()), "wrong host adapters")
    linked = host if shared else b1.calls(b1.objdump(bundle / record["candidate_soname"]))
    for method in consumed + fresh:
        check("__matcore_strict_tensor_v2" in b1.reachable(linked, [method]), "missing leaf edge from " + method)
    if projected:
        guards = [s.removesuffix("@plt") for s in imports if "SessionAbiV214checkBroadcastE" in s]
        check(record["projected_broadcast_frontiers"] == ",".join(map(str, projected)) and
              control.count("call @__mdsl_native_check_broadcast_v1(") == len(projected) and
              guards and all(g in linked for g in guards) and
              "__matcore_strict_tensor_v2" not in b1.reachable(linked, guards),
              "wrong composed broadcast guards")
    return record


def composed_attention(driver, root, source):
    output = root / "composed-attn"
    b1.cmd([driver, source, *COMPOSE, "-o", output])
    b1.require(b1.cmd([output]) == "packed attention residuals passed\n", "composed attention oracle")
    # Project first: f16 and f20 would otherwise consume their lhs. Only
    # destination relations may differ from the checked projection-only run.
    projected = (9, 15, 19)
    expected = {i: "_lhs" if i in (6, 7, 12, 22) else "" for i in range(4, 24) if i not in projected}
    record = inspect(output, expected, projected=projected)
    bundle = Path(str(output) + ".mdslc-private")
    reference = root / "projected-attn.mdslc-private"
    sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    b1.require(sorted(line.removesuffix("_lhs") for line in sites) ==
               sorted((reference / "tensor.ll.sites.txt").read_text().splitlines()),
               "composition changed projected frontiers or arithmetic signatures")
    needed = b1.needed(output)
    b1.require([n for n in needed if n.startswith("libmdslc-pattern-")] == [record["candidate_soname"]] and
               b1.STOCK not in needed and
               record["object_sha256"] == b1.sha(bundle / "math.o") and
               all(record["binding_sha256"] != checked_binding(root / name)["binding_sha256"]
                   for name in ("attn", "projected-attn")), "composed artifact not independently bound")
    # A schedule declaration appended after the digest is not bound by it.
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    for key in ("optimization", "projected_broadcast_frontiers", "reuse_lhs_frontiers"):
        b1.require(f"{key}={record[key]}" in prefix.splitlines(), "unbound composition field " + key)


def refusals(driver, root):
    bad = root / "refused"
    source = scalar.HERE / "general_bound.mdsl"

    def deny(args, diagnostic="reuse-last-use"):
        b1.cmd([driver, *args, "-o", bad], refuse=diagnostic)
        b1.require(not bad.exists() and not Path(str(bad) + ".mdslc-private").exists(), "published refused request")

    for extra in (["-c"], ["--native-shims", "optimized"], ["--gemm-output-tiles", "2,3"],
                  ["--gemm-output-tiles-peel-n", "2,3"], ["--candidate", "generated-strict"]):
        deny([source, *FLAGS, *extra])
    deny([source, *FLAGS, "--optimization", "none"], "duplicate --optimization")
    deny([source, "--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict", *OPT])
    deny([source, *scalar.FLAGS[:-2], *OPT])
    deny([source, *scalar.FLAGS[:-1], "generated-strict-avx2", *OPT])
    deny(["--program", *OPT], "unavailable for --program")
    deny([scalar.HERE / "max_exp.mdsl", *FLAGS], "eligible last-use binary lhs")

    # Neither single policy is a fallback. In projected.mdsl every reusable
    # map is already a projected consumer; general_bound.mdsl has no broadcast.
    deny([scalar.HERE / "projected.mdsl", *COMPOSE],
         "project-then-reuse requires at least one eligible last-use binary lhs")
    deny([scalar.HERE / "general_bound.mdsl", *COMPOSE],
         "project-then-reuse requires at least one eligible adjacent broadcast")
    packed = scalar.HERE.parents[1] / "examples" / "experimental" / "attention_residuals.mdsl"
    deny([packed, *COMPOSE, *OPT], "duplicate --optimization")
    for extra in (["--native-shims", "optimized"], ["--gemm-output-tiles", "2,3"], ["-c"]):
        deny([packed, *COMPOSE, *extra], "project-then-reuse requires --pipeline")

    # Same number of elements is not a liveness proof. Dimensions are read
    # where used, even when the source captured the dimension before the map.
    case = root / "live.mdsl"
    body = scalar.PRE + """
using M=m::tensor_view<float,2>;
MATCORE_REGION m::Result pipeline(M X,M Y,V B,M Out) noexcept {
  auto x=m::read(X,3,2);
  auto y=m::read(Y,3,2);
  auto v=m::read(B,2);
  auto k=m::extent(x,0);
  auto m0=m::rows(x);
  auto n0=m::cols(x);
  auto d=m::sub(x,y,m::Numerics::strict_f32);
  // LATER
  m::publish(d,Out);
  return m::complete();
}
int main(){return 0;}
"""
    for use in ("m::publish(x,Out);",
                "auto late=m::read(Y,k,2);",
                "auto late=m::read(Y,m0,n0);",
                "auto z=m::broadcast<1>(v,x,m::Numerics::strict_f32);"):
        case.write_text(body.replace("// LATER", use))
        deny([case, *FLAGS], "eligible last-use binary lhs")
    case.write_text(body.replace("sub(x,y", "add(x,y"))
    deny([case, *FLAGS], "source-derived general tensor math")


def shared_mse(driver, root, sdk):
    example = scalar.HERE.parents[1] / "examples/aten_mse"
    library = root / "libloss.so"
    b1.cmd([driver, example / "producer.mdsl", *FLAGS, "--shared-region", "-o", library])
    inspect(library, {3: "_lhs", 4: "_self"}, shared=True)
    host = root / "caller.cpp"
    host.write_text("""#include "producer.h"
#include <bit>
#include <cmath>
namespace m=matcore::mdsl;
using T=m::tensor_view<float,4>;
int main() {
  constexpr unsigned n=17;
  float x[n+1], out[n+2], expected[n];
  for(unsigned i=0;i<=n;++i) x[i]=float(i*i-0.25)/7.f;
  x[0]=-0.f; x[1]=0.f; x[4]=NAN; x[6]=-INFINITY; x[7]=-INFINITY;
  for(unsigned i=0;i<n;++i) {
    volatile float delta=x[i]-x[i+1];
    expected[i]=delta*delta;
  }
  auto matches=[&](float *p) {
    for(unsigned i=0;i<n;++i)
      if(std::isnan(expected[i]) ? !std::isnan(p[i]) :
         std::bit_cast<unsigned>(p[i])!=std::bit_cast<unsigned>(expected[i])) return false;
    return true;
  };
  T a{x,{1,1,1,n},n}, b{x+1,{1,1,1,n},n};
  T loss{out+1,{1,1,1,n},n-1,m::Access::read_write};
  for(float &v:out) v=-91.f;
  auto bad=pipeline(a,b,loss,1,1,1,n);
  if(bad || bad.error()!=m::Error::insufficient_capacity || bad.failed_frontier()!=5 ||
     bad.completed_frontier()!=4 || bad.publication_count()) return 1;
  for(float v:out) if(v!=-91.f) return 2;
  loss.capacity_elements=n;
  auto ok=pipeline(a,b,loss,1,1,1,n);
  if(!ok || ok.publication_count()!=1 || !matches(out+1) || out[0]!=-91.f || out[n+1]!=-91.f) return 3;
  loss.data=x+1;
  if(!pipeline(a,b,loss,1,1,1,n) || !matches(x+1)) return 4;
  T empty{nullptr,{1,0,7,n},0,m::Access::read_write};
  if(!pipeline(empty,empty,empty,1,0,7,n)) return 5;
}
""")
    include = sdk / "include" if sdk else scalar.HERE.parents[1] / "include"
    clang = [os.environ.get("MDSLC_TEST_CXX", "/usr/bin/clang++-21"), "--no-default-config",
             "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math", "-I", include, "-I", example]
    if b1.producer_sanitized(b1.cmd([driver, "--version"])):
        clang.append("-fsanitize=address,undefined")
    app = root / "caller"
    b1.cmd([*clang, host, library, "-Xlinker", "-rpath", "-Xlinker", root, "-o", app])
    b1.cmd([app])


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


def main():
    driver, root, sdk = scalar.producer("reuse")
    refusals(driver, root)
    reshape_roundtrip(driver, root)
    # Same sub signature at f4/f7; f4 may not destroy the x still needed by
    # f7, despite its publication to X. The later contraction stays fresh.
    for opt in ([], OPT):
        output = root / ("reuse" if opt else "fresh")
        b1.cmd([driver, scalar.HERE / "general_bound.mdsl", *scalar.FLAGS, *opt, "-o", output])
        b1.require(b1.cmd([output]) == "bound oracle passed\n", "wrong repeated-site result")
        inspect(output, {4: "", 7: "_lhs" if opt else "", 10: ""})
    fit = root / "fit.mdsl"
    fit.write_text("".join((scalar.HERE / name).read_text() for name in
                           ("general_unseen_fit.mdsl", "strict_oracle.h", "general_unseen_fit_oracle.h")))
    output = root / "fit"
    b1.cmd([driver, fit, *FLAGS, "-o", output])
    b1.require(b1.cmd([output]) == "fit oracle passed\n", "wrong rank-five residuals")
    inspect(output, {4: "_lhs", 5: "", 6: "_lhs", 7: "_self", 8: "", 9: "_lhs", 10: "", 13: ""})
    output = root / "division"
    b1.cmd([driver, scalar.HERE / "general_unseen_div.mdsl", *FLAGS, "-o", output])
    b1.require(b1.cmd([output]) == "division oracle passed\n", "mixed-destination division")
    inspect(output, {3: "", 5: "_lhs", 7: "_self"})
    output = root / "select"
    b1.cmd([driver, scalar.HERE / "general_unseen_select.mdsl", *FLAGS, "-o", output])
    b1.require(b1.cmd([output]) == "select oracle passed\n", "arm-only liveness")
    inspect(output, {5: "", 6: "_lhs", 9: "", 12: "", 15: "", 18: "", 21: "", 24: ""})
    no_storage = root / "no_storage.mdsl"
    no_storage.write_text(closure.PURE)
    destination = root / "no_storage"
    b1.cmd([driver, no_storage, *FLAGS, "-o", destination], refuse="eligible last-use binary lhs")
    b1.require(not destination.exists(), "pure SSA claimed a reusable buffer")
    output = root / "gate"
    b1.cmd([driver, scalar.HERE / "general_unseen_scalar.mdsl", *FLAGS, "-o", output])
    b1.require(b1.cmd([output]) == "scalar closure passed\n", "mixed scalar liveness")
    # The checked maps at 5,6,10,11,14 return ordinary f32, not buffers.
    inspect(output, {3: "", 4: "", 5: "", 6: "", 10: "", 11: "", 14: "", 17: "_lhs"})
    source = scalar.HERE.parents[1] / "examples" / "experimental" / "calibrated_flicker.mdsl"
    output = root / "flicker"
    b1.cmd([driver, source, *FLAGS, "-o", output])
    b1.require(b1.cmd([output]) == "PASS\n", "flicker with reuse")
    sites = b1.fields(Path(str(output) + ".mdslc-private") / "source-pattern.manifest")
    b1.require(sites["reuse_lhs_frontiers"] == "7,9,10,12,26", "detector storage liveness")
    # History remains live through both the normalization and the final
    # weighted sum. Only dead map inputs may become their own destinations.
    output = root / "attn"
    b1.cmd([driver, source.with_name("attention_residuals.mdsl"), *FLAGS, "-o", output])
    b1.require(b1.cmd([output]) == "packed attention residuals passed\n", "packed aggregation with reuse")
    inspect(output, {i: "_lhs" if i in (6, 7, 12, 16, 20, 22) else "" for i in range(4, 24)})
    projection.exercise(driver, root, sdk, checked_binding)
    composed_attention(driver, root, source.with_name("attention_residuals.mdsl"))
    energy = root / "composed-energy"
    b1.cmd([driver, root / "energy.mdsl", *COMPOSE, "-o", energy])
    b1.require(b1.cmd([energy]) == "energy oracle passed\n", "composed numerical and effect oracle")
    inspect(energy, {3: "", 8: "", 9: "_self", 10: "", 11: ""}, projected=(7,))
    lifetime = root / "composed-lifetime"
    b1.cmd([driver, scalar.HERE / "composed_lifetime.mdsl", *COMPOSE, "-o", lifetime])
    b1.require(b1.cmd([lifetime]) == "projected lifetimes passed\n", "projection changed a live snapshot")
    inspect(lifetime, {3: "", 7: "", 9: "", 10: "_lhs"}, projected=(6, 8))
    shared_mse(driver, root, sdk)
    print("last-use eligibility, oracles and shared caller passed")


if __name__ == "__main__":
    main()
