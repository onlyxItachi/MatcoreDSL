"""Render one physical main .mdsl; reuse exact P1 WHAT, oracle, guards and controls."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = HERE.parent / "source_pattern/call_return.mdsl"
ORIGINAL = "3717a4de99cca90dd0754a676299e39c2435e76cbd373ef0f3b6bbacf441f7e3"
RENDERED_SHA256 = "4cc1535d74526933e359cc08aba6a7788b0d3f020dce421ff32e21192c004f5d"


def render():
    data = P1.read_bytes()
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise ValueError("original P1 fixture changed")
    text = data.decode()
    prefix = text[:text.index("struct Sample {")]
    lo = prefix.index("constexpr unsigned warmups")
    hi = prefix.index("constexpr std::array<const char *,17>")
    prefix = prefix[:lo] + '''constexpr unsigned sequence_count = 4;
constexpr std::uint64_t payload_cap = 64ULL << 20;
constexpr const char *scope = "source-region-call-return+Result-move;retained-ownership;release-excluded";
struct Cell { unsigned m,k,n,repetitions; };
constexpr std::array<Cell,2> matrix{{{33,35,37,512},{33,140,37,512}}};
''' + prefix[hi:]
    controls = text[text.index("void numeric_control("):text.index("std::string common()")]
    full = (prefix + controls + (HERE / "host.inc").read_text()).encode()
    if hashlib.sha256(full).hexdigest() != RENDERED_SHA256:
        raise ValueError("timed source differs from the independently reviewed fixed interval: " +
                         hashlib.sha256(full).hexdigest())
    return full
