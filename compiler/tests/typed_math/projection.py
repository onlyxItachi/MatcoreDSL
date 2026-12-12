"""Check operation order, projected source operand and the executed source/ELF pairing."""
import os
from pathlib import Path
import re

import scalar

b1 = scalar.b1
FLAGS = [*scalar.FLAGS, "--optimization", "project-broadcast"]


def projected(driver, root, checked_binding, source, name, message, specs):
    out = root / name
    b1.cmd([driver, source, *FLAGS, "-o", out])
    b1.require(b1.cmd([out]) == message + " passed\n", "projected arithmetic execution")
    path = Path(str(out) + ".mdslc-private")
    binding = checked_binding(out)
    owner = path / binding["candidate_soname"]
    b1.require(binding["optimization"] == "project-broadcast" and
               binding["projected_broadcast_frontiers"] == ",".join(map(str, specs)) and
               "reuse_lhs_frontiers" not in binding,
               "incorrect projected binding")
    graph = (path / "region.executable.mlir").read_text()
    payload = (path / "tensor.ll.structured.mlir").read_text()
    ir = (path / "tensor.ll").read_text()
    sites = {}
    for line in (path / "tensor.ll.sites.txt").read_text().splitlines():
        m = re.fullmatch(r"frontier=(\d+) signature=(\d+)", line)
        b1.require(m and int(m[1]) not in sites, "non-fresh or duplicate projected site")
        sites[int(m[1])] = int(m[2])
    b1.require(graph.count("call @__mdsl_native_check_broadcast_v1(") == len(specs),
               "wrong projection guards")
    for f, (op, rank, small, axis) in specs.items():
        signature = op | (rank << 8) | (small << 16) | (axis << 24) | (128 << 32)
        sym = "__mdsl_tensor_body_" + str(signature)
        b1.require(f not in sites and sites.get(f + 1) == signature and
                   "call @__mdsl_native_checked_tensor_" + str(signature) + "(" in graph and
                   "func.func @" + sym + "(" in payload and "call void @" + sym + "(" in ir,
                   "producer materialized or wrong projected signature")
    if name == "projected":
        b1.require(len(sites) == 4 and "(d0, d1, d2) -> (d1)" in payload and
                   "arith.divf" in payload and "arith.subf" in payload,
                   "missing axis projection")
    elif name == "projected-energy":
        b1.require(set(sites) == {3, 8, 9, 10, 11} and
                   "(d0, d1, d2, d3, d4) -> (d3, d4)" in payload,
                   "lost rank-five projection or substituted the late calibration")
    else:
        # Two additional broadcasts are *not* interchangeable with the other three.
        b1.require(len(sites) == 17 and sites[11] & 255 == 11 and sites[21] & 255 == 11,
                   "different like-value or LHS broadcast folded")
    edges = b1.calls(b1.objdump(out))
    called = b1.reachable(edges, [x for x in edges if x.startswith("_Z8pipeline") and "." not in x])
    guards = [x.removesuffix("@plt") for x in called if "SessionAbiV214checkBroadcastE" in x]
    maps = [x.removesuffix("@plt") for x in called if "SessionAbiV212strictTensorE" in x]
    methods = b1.calls(b1.objdump(owner))
    leaf = "__matcore_strict_tensor_v2"
    b1.require(guards and maps and all(k in methods for k in guards + maps) and
               not any("SessionAbiV213consumeTensorE" in k for k in called) and
               leaf not in b1.reachable(methods, guards) and
               leaf in b1.reachable(methods, maps), "wrong projection/leaf ownership")


def shared(driver, root, sdk, src, checked_binding):
    # Split the same workload into a shared producer and an ordinary
    # independently optimized C++ host. Share its declaration, not any IR.
    declarations, region = src.read_text().split("MATCORE_REGION ")
    producer, host = region.split("#include <array>")
    (root / "api-projection.h").write_text(declarations + producer.partition("{")[0] + ";\n")
    # Keep the same number of source lines for the failure-location oracle.
    source = root / "projected-lib.mdsl"
    source.write_text('#include "api-projection.h"' + "\n" * declarations.count("\n") +
                      "MATCORE_REGION " + producer)
    caller = root / "host.cpp"
    caller.write_text('#include "api-projection.h"\n#include <array>' + host)
    library = root / "libprojected.so"
    b1.cmd([driver, source, *FLAGS, "--shared-region", "-o", library])
    record = checked_binding(library)
    receipt = b1.fields(Path(str(library) + ".mdslc-private") / "shared-region.manifest")
    b1.require(record["projected_broadcast_frontiers"] == "5,7,9,11" and
               receipt["library_sha256"] == b1.sha(library) and
               receipt["source_candidate_sha256"] == record["dso_sha256"], "wrong projected library")
    clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
             "-ffp-contract=off", "-fno-fast-math", "-I", sdk / "include"]
    if b1.producer_sanitized(b1.cmd([driver, "--version"])):
        clang.append("-fsanitize=address,undefined")
    app = root / "projected-app"
    b1.cmd([*clang, caller, library, "-Xlinker", "-rpath", "-Xlinker", root, "-o", app])
    b1.require(b1.cmd([app]) == "projected arithmetic passed\n", "projected shared arithmetic")


def exercise(driver, root, sdk, checked_binding):
    src = scalar.HERE / "projected.mdsl"
    control = root / "baseline"
    b1.cmd([driver, src, *scalar.FLAGS, "-o", control])
    b1.require(b1.cmd([control]) == "projected arithmetic passed\n", "fresh reference graph")
    projected(driver, root, checked_binding, src, "projected", "projected arithmetic",
              {5: (3, 3, 1, 1), 7: (4, 3, 1, 1), 9: (1, 3, 1, 1), 11: (2, 3, 1, 1)})
    packed = scalar.HERE.parents[1] / "examples" / "experimental" / "attention_residuals.mdsl"
    projected(driver, root, checked_binding, packed, "projected-attn", "packed attention residuals",
              {9: (4, 4, 3, 0), 15: (3, 3, 2, 1), 19: (4, 3, 2, 1)})

    # A read after publishing a contraction can overlap its output. The
    # late read must remain late even when its expansion disappears.
    energy = root / "energy.mdsl"
    energy.write_text("".join((scalar.HERE / p).read_text() for p in
                              ("general_unseen_energy.mdsl", "strict_oracle.h",
                               "general_unseen_energy_oracle.h")))
    projected(driver, root, checked_binding, energy, "projected-energy", "energy oracle",
              {7: (3, 5, 2, 3)})

    if sdk:
        shared(driver, root, sdk, src, checked_binding)

    # A tagged pair is not permission to drop a second use or silently
    # replace like's dimensions with an unrelated operand's dimensions.
    case = root / "invalid-plan.mdsl"
    dest = root / "must-not-exist"
    # No schedule stacking or implicit fallback to a different candidate.
    for invalid in (["-c"], ["--native-shims", "optimized"], ["--gemm-output-tiles", "2,3"]):
        b1.cmd([driver, src, *FLAGS, *invalid, "-o", dest], refuse="project-broadcast requires")
    b1.cmd([driver, src, *FLAGS, "--optimization", "reuse-last-use", "-o", dest],
           refuse="duplicate --optimization")
    b1.cmd([driver, "--program", *FLAGS[-2:], "-o", dest], refuse="unavailable for --program")
    b1.require(not dest.exists() and not Path(str(dest) + ".mdslc-private").exists(),
               "unsupported projected mode published artifacts")
    prefix = scalar.PRE + """using M=m::tensor_view<float,2>;
MATCORE_REGION m::Result pipeline(V X,M Y,M Z,M Out) noexcept {
  auto x=m::read(X,3);
  auto y=m::read(Y,2,3);
  auto z=m::read(Z,2,3);
  auto b=m::broadcast<1>(x,y,m::Numerics::strict_f32);
"""
    for args, late in (("z,b", ""), ("b,y", ""), ("y,b", "  m::publish(b,Out);\n"),
                       ("y,b", "  auto k=m::extent(b,0); auto later=m::read(Z,k,3);\n"),
                       ("y,b", "  auto mask=m::select_cmp<m::Predicate::equal>(y,z,y,b,m::Numerics::strict_f32);\n")):
        body = prefix + "  auto r=m::sub(" + args + ",m::Numerics::strict_f32);\n" + late
        case.write_text(body + "  m::publish(r,Out); return m::complete();\n}\nint main() {}\n")
        b1.cmd([driver, case, *FLAGS, "-o", dest], refuse="eligible adjacent broadcast")
        b1.require(not dest.exists() and not Path(str(dest) + ".mdslc-private").exists(),
                   "projected an ineligible program")
