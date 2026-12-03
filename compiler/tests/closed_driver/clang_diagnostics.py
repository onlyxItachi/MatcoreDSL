"""Exercise Clang diagnostics through the real admission and frozen-codegen CLI."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def refusal(source, phase, records):
    output = source.with_suffix(".exe")
    result = subprocess.run([sys.argv[1], str(source), "--region", "region", "-o", str(output)],
                            cwd=source.parent, capture_output=True, text=True, check=False)
    error = result.stderr
    if (result.returncode != 1 or result.stdout or output.exists() or output.is_symlink()
            or error.count(phase) != 1):
        raise AssertionError(f"{source.name}: exit={result.returncode}, {result.stdout=}\n{error}")
    last = -1
    for record in records:
        at = error.find(record)
        if at <= last or error.count(record) != 1:
            raise AssertionError(f"missing, repeated or disordered {record!r} in:\n{error}")
        last = at
    # The source may contain arbitrary words, including a #line filename;
    # check rendered location prefixes and snippet gutters, not arbitrary text.
    if re.search(r"presumed-\w+:[0-9]+:|^\s*[78][0-9]{3}\s*\|", error, re.MULTILINE):
        raise AssertionError(f"presumed source location in diagnostic:\n{error}")


with tempfile.TemporaryDirectory(prefix="mdslc-clang-diagnostics-") as directory:
    root = Path(directory).resolve()
    header = root / "helper.hpp"
    header.write_text(
        '#line 7000 "presumed-header"\n'
        '#define INVALID_SUM(x) ((x) + (x))\n'
        'template<class T> T broken(T x) {\n'
        '  return INVALID_SUM(x);\n'
        '}\n', encoding="utf-8")
    source = root / "type-error.mdsl"
    source.write_text(
        '#include <matcore/region.h>\n'
        '#include "helper.hpp"\n'
        'using namespace matcore::mdsl;\n'
        '#line 8000 "presumed-main"\n'
        'MATCORE_REGION Result region(Storage A, Shape m, Shape k) noexcept {\n'
        '  auto a = read(A,m,k);\n'
        '  auto c = broken(a);\n'
        '  return complete();\n'
        '}\n', encoding="utf-8")
    refusal(source, "closed host Clang syntax/type validation failed:", [
        f"{header}:4:10: error: invalid operands",
        f"{header}:2:29: note: expanded from macro 'INVALID_SUM'",
        f"{source}:7:12: note: in instantiation of function template specialization",
    ])

    source = root / "missing-include.mdsl"
    source.write_text('#include "absent-issue118.hpp"\n', encoding="utf-8")
    refusal(source, "closed host Clang syntax/type validation failed:", [
        f"{source}:1:10: fatal error: 'absent-issue118.hpp' file not found",
    ])

    # Ordinary host alias validation happens during Clang LLVM emission,
    # after this well-formed region has cleared admission and its replay.
    source = root / "late-alias.mdsl"
    source.write_text(
        '#include <matcore/region.h>\nusing namespace matcore::mdsl;\n'
        'MATCORE_REGION Result region(Storage A,Storage B,Storage C,Shape m,Shape k,Shape n) noexcept {\n'
        '  auto a=read(A,m,k); auto b=read(B,k,n); auto c=gemm(a,b,Numerics::strict_f32);\n'
        '  publish(c,C); observe(C); return complete();\n}\n'
        '#line 8000 "presumed-alias"\n'
        'extern "C" int diagnostics_alias() __attribute__((\n'
        'alias("mdslc_missing_diagnostics_target")));\n'
        'int main() { return 0; }\n', encoding="utf-8")
    refusal(source, "closed host LLVM generation failed:", [
        f"{source}:9:1: error: alias must point to a defined variable or function",
        f"{source}:9:1: note: the function or variable specified in an alias must refer to its mangled name",
    ])
