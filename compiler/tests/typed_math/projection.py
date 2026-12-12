"""Check operation order, projected source operand and the executed source/ELF pairing."""
from pathlib import Path
import re

import scalar

b1 = scalar.b1
FLAGS = [*scalar.FLAGS, "--optimization", "project-broadcast"]


def projected(driver, root, source, name, message, specs):
    out = root / name
    b1.cmd([driver, source, *FLAGS, "-o", out])
    b1.require(b1.cmd([out]) == message + " passed\n", "projected arithmetic execution")
    path = Path(str(out) + ".mdslc-private")
    binding = b1.fields(path / "source-pattern.manifest")
    owner = path / binding["candidate_soname"]
    b1.require(binding["optimization"] == "project-broadcast" and
               binding["projected_broadcast_frontiers"] == ",".join(map(str, specs)) and
               "reuse_lhs_frontiers" not in binding and binding["dso_sha256"] == b1.sha(owner),
               "incorrect projected binding")
    graph = (path / "region.executable.mlir").read_text()
    payload = (path / "tensor.ll.structured.mlir").read_text()
    ir = (path / "tensor.ll").read_text()
    entries = re.findall(r"frontier=(\d+) signature=(\d+)", (path / "tensor.ll.sites.txt").read_text())
    sites = {int(f): int(s) for f, s in entries}
    b1.require(len(entries) == len(sites) and
               graph.count("call @__mdsl_native_check_broadcast_v1(") == len(specs),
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
    b1.require(guards and maps and leaf not in b1.reachable(methods, guards) and
               leaf in b1.reachable(methods, maps), "wrong projection/leaf ownership")


def exercise(driver, root):
    src = scalar.HERE / "projected.mdsl"
    control = root / "baseline"
    b1.cmd([driver, src, *scalar.FLAGS, "-o", control])
    b1.require(b1.cmd([control]) == "projected arithmetic passed\n", "fresh reference graph")
    projected(driver, root, src, "projected", "projected arithmetic",
              {5: (3, 3, 1, 1), 7: (4, 3, 1, 1), 9: (1, 3, 1, 1), 11: (2, 3, 1, 1)})
    packed = scalar.HERE.parents[1] / "examples" / "experimental" / "attention_residuals.mdsl"
    projected(driver, root, packed, "projected-attn", "packed attention residuals",
              {9: (4, 4, 3, 0), 15: (3, 3, 2, 1), 19: (4, 3, 2, 1)})

    # A tagged pair is not permission to drop a second use or silently
    # replace like's dimensions with an unrelated operand's dimensions.
    case = root / "invalid-plan.mdsl"
    dest = root / "must-not-exist"
    prefix = scalar.PRE + """using M=m::tensor_view<float,2>;
MATCORE_REGION m::Result pipeline(V X,M Y,M Z,M Out) noexcept {
  auto x=m::read(X,3);
  auto y=m::read(Y,2,3);
  auto z=m::read(Z,2,3);
  auto b=m::broadcast<1>(x,y,m::Numerics::strict_f32);
"""
    for args, late in (("z,b", ""), ("b,y", ""), ("y,b", "  m::publish(b,Out);\n")):
        body = prefix + "  auto r=m::sub(" + args + ",m::Numerics::strict_f32);\n" + late
        case.write_text(body + "  m::publish(r,Out); return m::complete();\n}\nint main() {}\n")
        b1.cmd([driver, case, *FLAGS, "-o", dest], refuse="eligible adjacent broadcast")
        b1.require(not dest.exists() and not Path(str(dest) + ".mdslc-private").exists(),
                   "projected an ineligible program")
