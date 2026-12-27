#!/usr/bin/env python3
"""A projected operand must survive through each checked fused terminal."""
import re

import map_chain
import scalar
import reuse

check, b1 = scalar.b1.require, scalar.b1
FLAGS = [*scalar.FLAGS, "--optimization", "project-broadcast+fuse-map-chain"]


def main():
    driver, root, sdk = scalar.producer("project-chain")
    text = (scalar.HERE / "project_chain.mdsl").read_text()
    markers = (("rowLine", "auto row="), ("colLine", "auto col="),
               ("gainLine", "auto scale="), ("publishLine", "m::publish(total,"))
    source, exe, output = map_chain.build(driver, root, sdk, text, FLAGS, "project_chain.cpp", markers)
    check(b1.cmd([exe]) == "projected chains passed\n", "projected chain oracle")
    record = map_chain.inspect(
        output, 3, {9: "32B", 15: "32B", 20: "42", 25: "1S"}, 27,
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
        # A projection and a self-map sequence in different parts of the
        # same function are not a projected chain. Check a second use too.
        for label, use in (("separate", ""), ("late", "m::publish(grid,Early);")):
            probe, bad = root / (label + ".mdsl"), root / label
            body = """  auto grid=m::broadcast<1>(gain,x,m::Numerics::strict_f32);
  auto p=m::sub(x,grid,m::Numerics::strict_f32);
"""
            if not use:
                body += "  m::publish(p,Early);\n  auto q=m::mul(x,x,m::Numerics::strict_f32);\n"
            body += f"""  auto d=m::mul({('p,p' if use else 'q,q')},m::Numerics::strict_f32);
  auto z=m::sum(d,m::Numerics::strict_f32);
  m::publish(z,Total);
  {use}
  return m::complete();
}}
int main() {{ return 0; }}
"""
            probe.write_text(text.partition("  auto v=")[0] + "  auto gain=m::read(Gain,g);\n" + body)
            b1.cmd([driver, probe, *FLAGS, "-o", bad], refuse=re.escape(FLAGS[-1]) + " requires a sole-use broadcast")
            check(not bad.exists() and not bad.with_suffix(".mdslc-private").exists(), "output on refusal")
    print("Projected chain tests passed")


if __name__ == "__main__":
    main()
