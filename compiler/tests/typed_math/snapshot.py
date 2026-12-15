#!/usr/bin/env python3
"""Ordered scalar storage snapshot and success-only f32 SSA issue."""
import scalar


def main():
    driver, root, sdk = scalar.producer("snapshot")
    b1 = scalar.b1
    src = (scalar.HERE / "snapshot.mdsl").read_text()
    anchors = {"earlyLine": "m::read(X)", "lateLine": "m::read(Late)", "deadLine": "m::read(Guard)",
               "lastLine": "m::publish(score,"}
    lines = {name: next(i for i, text in enumerate(src.splitlines(), 1) if token in text)
             for name, token in anchors.items()}
    source, exe = root / "reads.mdsl", root / "reads"
    source.write_text(src + "".join(f"constexpr unsigned {name}={line};\n" for name, line in lines.items()) +
                      (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "snapshot_oracle.h").read_text())
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "scalar snapshots passed\n", "rank-zero snapshot oracle did not finish")
    scalar.artifacts(exe, "snapshot", b1.producer_sanitized(b1.cmd([driver, "--version"])), sdk)
    if not sdk:
        b1.cmd([driver, source, "--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict",
                "-o", root / "hybrid"], refuse="hybrid.*scalar")
        # An ordered read is not a mathematical kernel. No new execution
        # capability for a region with only storage operations.
        effects = root / "effects_only.mdsl"
        effects.write_text(src.replace("auto score=m::add(x,y,m::Numerics::strict_f32);", "")
                              .replace("m::publish(score,Out);", "m::publish(y,Out);") + "\nint main(){}\n")
        b1.cmd([driver, effects, *scalar.FLAGS, "-o", root / "not-math"], refuse="at least one supported strict")
    print("checked late, failed, dead and bit-preserving scalar snapshots passed")


if __name__ == "__main__":
    main()
