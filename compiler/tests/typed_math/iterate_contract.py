"""Cross-coordinate temporal states: compare source and inspect the issued and linked bodies."""
import os
from pathlib import Path
import re
from string import Template

import iterate_contract_user
import reuse
import scalar

b1 = scalar.b1
check = b1.require


def contract(rank, right, matrix_axis):
    return str(30 | (rank << 8) | (2 << 16) | (right << 24) | (matrix_axis << 32))


def flow(fn, bundle, recipe, symbol, *modules):
    rank = (int(recipe) >> 8) & 255
    structured = (bundle / "tensor.ll.structured.mlir").read_text()
    high = re.search("func.func @" + symbol + r"\(.*?\n  \}", structured, re.S)
    check(high and high[0].count("scf.for") == 1 and high[0].count("iter_args") == 1 and
          high[0].count("linalg.fill") == high[0].count("linalg.generic") == 1 and
          high[0].count('"parallel"') == rank and high[0].count('"reduction"') == 1 and
          high[0].index("scf.for") < high[0].index("linalg.fill") < high[0].index("linalg.generic"),
          "whole state lost its enclosing loop or per-trip initialization: " + recipe)
    check(fn and fn[0].count("scf.for") == 2*rank + 2 and
          "to %arg4 " in fn[0].partition("iter_args")[0] and
          not re.search(r"alloc|call|fastmath|memref\.copy", fn[0]),
          "unexpected transition realization: " + recipe)
    for module in modules:
        body = re.search(r"^define internal void @" + symbol + r"\(.*?\n\}", module, re.M | re.S)
        check(body and module.count("call void @" + symbol + "(") == 1,
              "missing or disconnected whole-state kernel")
        ops = re.findall(r"(%[\w.-]+) = f(\w+) float (%[\w.-]+), (%[\w.-]+)", body[0])
        check([op[1] for op in ops] == ["mul", "add"] and ops[1][3] == ops[0][0] and
              f"store float {ops[1][0]}," in body[0] and
              not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf|call)\b", body[0]),
              "step is not an ordered product followed by accumulation: " + recipe)


def transport(driver, root, sdk, sanitized, artifacts):
    output = iterate_contract_user.exercise(driver, root, sdk, sanitized)
    sites = {4: contract(3, 0, 0), 5: contract(3, 1, 0), 9: contract(3, 1, 1),
             10: contract(3, 0, 1), 14: contract(3, 0, 0)}
    artifacts(output, sdk, sites, sanitized, library=bool(sdk))
    if not sdk:
        # Probe the issued dispatcher directly; this test link has no
        # authority to replace the separately exercised region route.
        llvm = Path(str(output) + ".mdslc-private") / "tensor.ll"
        app = root / "contract_dispatch"
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
                 "-fno-fast-math", "-ffp-contract=off"]
        if sanitized:
            clang.append("-fsanitize=address,undefined")
        b1.cmd([*clang, scalar.HERE / "iterate_contract_dispatch.cpp", llvm, "-o", app])
        check(b1.cmd([app]) == "contract dispatch passed\n", "private dispatcher")
