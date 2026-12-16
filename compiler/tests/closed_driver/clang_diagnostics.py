"""Exercise Clang diagnostics through the real admission and frozen-codegen CLI."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check_diagnostics(status, stdout, error, phase, records):
    # Compiler refusal is deliberately exit 1. A sanitizer finding must not
    # become a successful negative test, even if its runtime also returns 1.
    report = (r"(?m)^(?:==[0-9]+==)?[ \t]*(?:(?:ERROR|SUMMARY):[ \t]*)?"
              r"(?:AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer):"
              r"|^.*:[0-9]+:[0-9]+: runtime error:")
    if status != 1 or stdout or error.count(phase) != 1 or re.search(report, error):
        raise AssertionError(f"unexpected refusal: {status=}, {stdout=}\n{error}")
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


def refusal(source, phase, records):
    output = source.with_suffix(".exe")
    result = subprocess.run([sys.argv[1], str(source), "--region", "region", "-o", str(output)],
                            cwd=source.parent, capture_output=True, text=True, check=False)
    if output.exists() or output.is_symlink():
        raise AssertionError(f"failed compilation published {output}\n{result.stderr}")
    check_diagnostics(result.returncode, result.stdout, result.stderr, phase, records)


# Falsify the exact validator without introducing a native memory defect.
control = "validation failed: /physical.cpp:1:1: error: fixture\n"
records = ["/physical.cpp:1:1: error: fixture"]
check_diagnostics(1, "", control, "validation failed:", records)
# A real physical path can contain sanitizer names without being a report.
path_record = "/tmp/AddressSanitizer-build/physical.cpp:1:1: error: fixture"
check_diagnostics(1, "", "validation failed: " + path_record + "\n",
                  "validation failed:", [path_record])
for status, suffix in [(86, ""), (1, "ERROR: AddressSanitizer: fixture"),
                       (1, "==123==ERROR: AddressSanitizer: fixture"),
                       (1, "AddressSanitizer:DEADLYSIGNAL"),
                       (1, "ERROR: LeakSanitizer: fixture"),
                       (1, "SUMMARY: UndefinedBehaviorSanitizer: fixture"),
                       (1, "/fixture.cpp:2:3: runtime error: fixture")]:
    try:
        check_diagnostics(status, "", control + suffix, "validation failed:", records)
    except AssertionError:
        pass
    else:
        raise AssertionError("sanitizer result accepted as a compiler refusal")


with tempfile.TemporaryDirectory(prefix="mdslc-clang-diagnostics-") as directory:
    root = Path(directory).resolve()
    for mode, expected in [
        ([], ["default hybrid", "--pipeline mlir-native --candidate generated-strict",
              "libNAME.so", ".mdslc-private", "stock schedule:"]),
        (["--program"], ["--host SOURCE", "--region SOURCE NAME", "2..8", "Hybrid only",
                         "at least one region", "exactly one ordinary C++ main"]),
    ]:
        help_result = subprocess.run([sys.argv[1], *mode, "--help"], cwd=root, capture_output=True, text=True)
        if (help_result.returncode or help_result.stderr or
                not all(word in help_result.stdout for word in expected) or list(root.iterdir())):
            raise AssertionError(f"unexpected help response: {help_result}")
        inputs = ["--host", "caller.cpp", "--region"] if mode else []
        region = ["example.mdsl", "region"] if mode else ["example.mdsl", "--region", "region"]
        duplicate = subprocess.run([sys.argv[1], *mode, *inputs, *region,
                                    "--candidate", "generated-strict", "--candidate", "automatic",
                                    "-o", "app"], cwd=root, capture_output=True, text=True)
        check_diagnostics(duplicate.returncode, duplicate.stdout, duplicate.stderr,
                          "duplicate --candidate", ["select one candidate per invocation"])
        if list(root.iterdir()):
            raise AssertionError("duplicate candidate created an artifact")

    # Well-formed C++ with statically invalid mathematical shapes. Neither
    # a dead use nor an empty result suppresses validation at the real site.
    for name, call, message in [
        ("broadcast", "broadcast<2>(y,x,m::Numerics::strict_f32)", "statically incompatible broadcast axes"),
        ("contract", "contract<3,0>(x,y,m::Numerics::strict_f32)", "statically incompatible contraction axes"),
        ("product", "read(X,4294967296ULL,4294967296ULL,1,1)", "static extent product overflows"),
    ]:
        source = root / (name + ".mdsl")
        prefix = "  auto bad = "
        source.write_text(
            '#include <matcore/region.h>\nnamespace m = matcore::mdsl;\n'
            '#line 8123 "presumed-math"\n'
            'MATCORE_REGION m::Result region(m::tensor_view<float,4> X,m::tensor_view<float,1> Y) noexcept {\n'
            '  auto x = m::read(X,2,0,3,4);\n'
            '  auto y = m::read(Y,5);\n'
            f'{prefix}m::{call};\n'
            '  return m::complete();\n}\n', encoding="utf-8")
        refusal(source, message, [f"{source}:7:{len(prefix)+1}: closed-region admission: {message}"])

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
