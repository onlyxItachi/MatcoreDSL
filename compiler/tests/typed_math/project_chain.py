#!/usr/bin/env python3
"""A projected operand must survive through each checked fused terminal."""
import map_chain
import map_pair
from mixed_run import mixed_run
import scalar
import reuse

check, b1 = scalar.b1.require, scalar.b1
FLAGS = map_chain.FLAGS


def boundaries(driver, root, text):
    prefix = text.partition("  auto v=")[0] + """  auto gain=m::read(Gain,g);
  auto grid=m::broadcast<1>(gain,x,m::Numerics::strict_f32);
  auto p=m::sub(x,grid,m::Numerics::strict_f32);
"""

    def issue(label, body, expected=None):
        source, out = root / (label + ".mdsl"), root / label
        caller = """int main() {
  float x=5, gain=3, early=-1, total=-1;
  constexpr auto rw=m::Access::read_write;
  auto r=pipeline({&x,{1,1,1},1},{},{&gain,{1},1},{&early,{1,1,1},1,rw},
                  {},{},{},{&total,1,rw},1,1,1,1,1,1);
  return !r || r.completed_frontier()!=%d || early!=%d || total!=%s;
}
""" % expected if expected else "int main() { return 0; }\n"
        source.write_text(prefix + body + "  return m::complete();\n}\n" + caller)
        args = [driver, source, *FLAGS, "-o", out]
        if expected:
            b1.cmd(args)
            b1.cmd([out])
        else:
            b1.cmd(args, refuse="fuse-map-chain requires")
            check(not out.exists() and not out.with_suffix(".mdslc-private").exists(), "output on refusal")
        return out

    # Neither an unrelated run nor a later use of grid permits its projection.
    # Keep the broadcast at f3 and fuse only the legal arithmetic.
    grid = 11 | 1 << 8 | 3 << 16 | 1 << 24
    fold = """  auto d=m::mul(p,p,m::Numerics::strict_f32);
  auto z=m::sum(d,m::Numerics::strict_f32);
  m::publish(z,Total);
"""
    separate = issue("separate", "  m::publish(p,Early);\n  auto q=m::mul(x,x,m::Numerics::strict_f32);\n"
                     + fold.replace("mul(p,p", "mul(q,q"), (10, 2, 625))
    map_chain.inspect(separate, 3, {8: "22S"}, 9, {8: (0, 0)},
                      fresh={3: grid, 4: map_pair.signature(3, 3)})
    late = issue("late", fold + "  m::publish(grid,Early);\n", (9, 3, 4))
    map_chain.inspect(late, 3, {6: "32S"}, 8, {6: (0, 2)}, fresh={3: grid})

    # The projection is not an arithmetic operation at either bound.
    issue("single", "  m::publish(p,Early);\n")
    steps = "".join(f"  auto {b}=m::mul({a},{a},m::Numerics::strict_f32);\n"
                    for a, b in zip("pqrst", "qrstu"))
    eight = issue("eight", steps + fold.replace("mul(p,p", "mul(u,u"), (13, -1, "0x1p64F"))
    map_chain.inspect(eight, 3, {11: "3222222S"}, 12, {11: (0, 1)}, projections={11: (1, 1)})


def main():
    driver, root, sdk = scalar.producer("project-chain")
    text = (scalar.HERE / "project_chain.mdsl").read_text()
    markers = (("rowLine", "auto row="), ("colLine", "auto col="),
               ("gainLine", "auto scale="), ("publishLine", "m::publish(total,"))
    source, exe, output = map_chain.build(driver, root, sdk, text, FLAGS, "project_chain.cpp", markers)
    check(b1.cmd([exe]) == "projected chains passed\n", "projected chain oracle")
    record = map_chain.inspect(
        output, 3, {9: "32B", 15: "32B", 20: "42", 25: "2S"}, 27,
        {9: (0, 1), 15: (0, 1), 20: (0, 2), 25: (0, 2)},
        projections={9: (2, 0), 15: (2, 1), 20: (1, 1), 25: (1, 2)},
        reads=3, library=bool(sdk), retired="10:9,15:2,16:15,21:20,25:1,25:3" if sdk else "")
    if not sdk:
        baseline = root / "normal"
        b1.cmd([driver, source, *scalar.FLAGS, "-o", baseline])
        check(b1.cmd([baseline]) == "projected chains passed\n", "materialized oracle")
        fresh = reuse.checked_binding(baseline)
        check(fresh["optimization"] == "none" and
              fresh["source_context_sha256"] == record["source_context_sha256"] and
              fresh["binding_sha256"] != record["binding_sha256"] and
              not {"projected_broadcast_frontiers", "fused_map_frontiers"} & fresh.keys(),
              "source drift or reused binding")
        boundaries(driver, root, text)
    mixed_run(driver, root / "mixed", sdk)
    print("Projected chain tests passed")


if __name__ == "__main__":
    main()
