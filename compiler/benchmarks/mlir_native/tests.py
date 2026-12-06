#!/usr/bin/env python3
"""Falsify timing interpretation without executing or measuring a compiler."""
import unittest
import json
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
from hashlib import sha256
from tempfile import TemporaryDirectory
import private_outputs as po
from run import analyze, sha, shell_request, avx2_fixture, AVX2_SOURCE_SHA, AVX2_MEASURE_SHA


def rows(a=2_000_000, c=1_800_000):
    return [{"label": label, "group": group,
             "ns_per_call": ns/1000,
             "samples": [{"wall_ns": ns, "calls": 1000} for _ in range(5)]}
            for group in range(4) for label, ns in (("A", a), ("C", c))]


class AnalysisTests(unittest.TestCase):
    def test_mkn_checkouts_match_pinned_production_tree(self):
        revision = "a"*40
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"compiler").mkdir()
            (root/"CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={root}/compiler\nCMAKE_BUILD_TYPE:STRING=Release\n")
            driver = root/"bin"/"mdslc-region"
            def check(paths, ancestor=True):
                def git(argv):
                    self.assertEqual(argv[:3], ["git","-C",root])
                    sub = argv[3:]
                    if sub == ["rev-parse","HEAD"]:
                        return revision
                    if sub == ["status","--porcelain"]:
                        return ""
                    if sub[:2] == ["merge-base","--is-ancestor"]:
                        self.assertEqual(sub[2:], [po.MKN_PIN_REV,revision])
                        if not ancestor:
                            raise RuntimeError("not descended from the reviewed pins")
                        return ""
                    self.assertEqual(sub, ["diff","--name-only",po.MKN_PIN_REV,revision,"--","compiler",
                                           ":(exclude)compiler/tests",":(exclude)compiler/benchmarks"])
                    return "\n".join(p for p in paths if p.startswith("compiler/") and
                                     not p.startswith(("compiler/tests/","compiler/benchmarks/")))
                return po.build_config(driver, git, {}, sha, revision, mkn=True)
            controls = ["docs/record.md", "compiler/benchmarks/mlir_native/run.py", "compiler/tests/oracle.cpp"]
            self.assertEqual(check(controls)["head"], revision)
            for path in ("compiler/lib/mlir/MatcoreCpuFusedGemmCandidate.cpp", "compiler/CMakeLists.txt"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "source changes"):
                    check(controls + [path])
            with self.assertRaisesRegex(RuntimeError, "not descended"):
                check(controls, ancestor=False)

    def test_mkn_separate_producer_and_exact_raw_graph(self):
        digest, revision = "f"*64, "a"*40
        po.producer_contrast(po.MKN_OLD_DRIVER, digest, digest, revision, mkn=True)
        for args in ((po.OLD_DRIVER, digest, digest, revision), (po.MKN_OLD_DRIVER, digest, "b"*64, revision),
                     (po.MKN_OLD_DRIVER, digest, digest, po.MKN_BASE)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                po.producer_contrast(*args, mkn=True)
        with self.assertRaises(ValueError):
            po.producer_contrast(po.MKN_OLD_DRIVER, digest, digest, revision)
        head = f"define void @{po.LEAF}(ptr %1, ptr noalias %22, ptr noalias %29) {{\n".encode()
        raw = head + b"  ; new loop bounds\n  ret void\n}\n"
        new = b"; ModuleID = 'M'\n" + raw
        old = new.replace(b"new loop bounds",b"old loop bounds")
        # Only this tiny synthetic raw graph is pinned in the unit test.
        with patch.object(po, "MKN_RAW", sha256(raw.replace(b"ptr noalias ",b"ptr ")).hexdigest()):
            po.mkn_llvm(old,new)
            for bad in (old, new.replace(b"new loop",b"wrong loop"), new.replace(b"ptr %1,",b"ptr noalias %1,"),
                        new.replace(b"ptr noalias %29", b"ptr %29"), new+b"; noalias", new+b"; changed metadata"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    po.mkn_llvm(old,bad)

    def test_mkn_stages_keep_outer_schedule_and_private_facts(self):
        outer, inner = b"old outer program\n", b"new inner program\n"
        post = b"linalg.generic producer\nlinalg.generic consumer\n"
        h = lambda b: sha256(b).hexdigest()
        with TemporaryDirectory() as tmp, patch.object(po, "MKN_INNER", h(inner)):
            old,new = Path(tmp)/"old",Path(tmp)/"new"
            old.mkdir(); new.mkdir()
            (old/"gemm.ll.transform.mlir").write_bytes(outer)
            programs = b"module {\n" + outer + inner + b"}\n"
            (new/"gemm.ll.transform.mlir").write_bytes(programs)
            (new/"gemm.ll.bufferized.mlir").write_bytes(post)
            left = {"llvm_private_data_recipe":po.RECIPE, "scheduled_sha256":"same-tensor-panel",
                    "transform_sha256":h(outer), "bufferized_sha256":"original-buffer", "llvm_sha256":"old-math"}
            right = left | {"inner_schedule_recipe":"both_postbuffer_generalize_mkn_v1",
                    "outer_tensor_transform_sha256":h(outer), "pre_inner_bufferized_sha256":"original-buffer",
                    "postbuffer_inner_transform_sha256":h(inner), "transform_sha256":h(programs),
                    "bufferized_sha256":h(post), "llvm_sha256":"new-math"}
            po.mkn_stages(old,new,left,right)
            for key in ("llvm_private_data_recipe","inner_schedule_recipe","outer_tensor_transform_sha256",
                        "pre_inner_bufferized_sha256","postbuffer_inner_transform_sha256","scheduled_sha256","foreign"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    po.mkn_stages(old,new,left,right | {key:"wrong"})
            for wrong in (inner+outer, b"module {\n"+outer+outer+b"}\n", programs+b"trailing"):
                (new/"gemm.ll.transform.mlir").write_bytes(wrong)
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    po.mkn_stages(old,new,left,right)
            (new/"gemm.ll.transform.mlir").write_bytes(programs)
            (new/"gemm.ll.bufferized.mlir").write_bytes(b"linalg.generic\nlinalg.matmul\n")
            with self.assertRaises(ValueError):
                po.mkn_stages(old,new,left,right)

    def test_observable_c_fixture_uses_original_main(self):
        # measure.h's implicit successful return is defined only for main.
        # Freeze both original source files; never macro-rename that entry.
        root = Path(__file__).parent
        self.assertEqual(sha(root/"two_gemm.mdsl"), AVX2_SOURCE_SHA)
        self.assertEqual(sha(root/"measure.h"), AVX2_MEASURE_SHA)
        avx2_fixture(sha(root/"two_gemm.mdsl"), sha(root/"measure.h"))
        for source, measure in (("0"*64, AVX2_MEASURE_SHA), (AVX2_SOURCE_SHA, "0"*64),
                                (AVX2_MEASURE_SHA, AVX2_SOURCE_SHA)):
            with self.subTest(source=source, measure=measure), self.assertRaises(ValueError):
                avx2_fixture(source, measure)

    def test_private_producer_and_ir_contrast(self):
        new, revision = "a"*64, "b"*40
        po.producer_contrast(po.OLD_DRIVER, new, new, revision)
        for args in [(new, po.OLD_DRIVER, po.OLD_DRIVER, revision), (po.OLD_DRIVER, new, "f"*64, revision),
                     (po.OLD_DRIVER, po.OLD_DRIVER, po.OLD_DRIVER, revision), (po.OLD_DRIVER, new, new, po.OLD_REV)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                po.producer_contrast(*args)
        old = (f"define void @{po.LEAF}(ptr %8, ptr %22, ptr %29, i64 %30) {{\n"
               "  %31 = fmul float %x, %y\n}\n").encode()
        expected = old.replace(b"ptr %22,", b"ptr noalias %22,").replace(b"ptr %29,", b"ptr noalias %29,")
        po.ir_contrast(old, expected)
        for altered in (old, expected.replace(b"fmul", b"fadd"), expected.replace(b"ptr %8", b"ptr noalias %8"),
                        expected.replace(b"ptr noalias %29", b"ptr %29"), expected+b"; extra"):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                po.ir_contrast(old, altered)

    def test_private_reached_code_not_just_object_hash(self):
        base = {k: {"reached_math_sha256":"old" if k in "AC" else "new",
                    "host_text_sha256":"hybrid" if k in "AB" else "native"} for k in "ABCD"}
        po.code_contrast(base)
        for mode in ("missing_arm","stale_private","host_changed","only_unreached_code_changed"):
            changed = deepcopy(base)
            if mode == "missing_arm":
                del changed["C"]
            elif mode == "stale_private":
                changed["D"]["reached_math_sha256"] = "old"
            elif mode == "host_changed":
                changed["B"]["host_text_sha256"] = "other host"
            else:
                for arm in changed.values():
                    arm["reached_math_sha256"] = "same"
            with self.subTest(mode=mode), self.assertRaises(po.NoCodeContrast if mode.startswith("only") else ValueError):
                po.code_contrast(changed)
        old = "100 <wrapper>:\n  100:\tcall   210 <memset@plt>\n  105:\tret\n"
        new = "400 <wrapper>:\n  400:\tcall   510 <memset@plt>\n  405:\tret\n"
        self.assertEqual(po.linked_instructions(old,"wrapper"), po.linked_instructions(new,"wrapper"))
        self.assertNotEqual(po.linked_instructions(old,"wrapper"),
                            po.linked_instructions(new.replace("memset","memcpy"),"wrapper"))
        straight = "100 <w>:\n  100: jne 105 <w+0x5>\n  102: mulss %xmm1,%xmm0\n  105: ret\n"
        padded = "400 <w>:\n  400: jne 40a <w+0xa>\n  402: mulss %xmm1,%xmm0\n  405: nopl (%rax)\n  40a: ret\n"
        self.assertEqual(po.linked_instructions(straight,"w"), po.linked_instructions(padded,"w"))

    def test_private_bundle_math_control_and_owner(self):
        def write(root, new, fault=""):
            root.mkdir(exist_ok=True)
            stages = ("semantic","structured","transform","scheduled","bufferized")
            m = {"address_sanitizer":"off", "provider_sha256":"none", "accelerator_count":"0",
                 "relink_kit_sha256":"wrong" if fault == "kit" else "same"}
            leaf = {"llvm_private_data_recipe":po.RECIPE} if new else {}
            files = {"region_structured":"region.executable.mlir", "region_control_llvm":"region.control.ll",
                     "object":"gemm.o", "llvm":"gemm.ll", **{s:f"gemm.ll.{s}.mlir" for s in stages}}
            for key, name in files.items():
                content = name + ("new" if new and key in ("llvm","object") or key == fault else "")
                (root/name).write_text(content)
                m[key+"_sha256"] = sha(root/name)
                if key in stages or key == "llvm":
                    leaf[key+"_sha256"] = sha(root/name)
            if fault == "recipe":
                leaf["llvm_private_data_recipe"] = "new-math"
            serialize = lambda obj: "".join(f"{k}={v}\n" for k,v in obj.items())
            (root/"gemm.ll.manifest").write_text(serialize(leaf))
            m["issuer_manifest_sha256"] = sha(root/"gemm.ll.manifest")
            prefix = serialize(m)
            domain = "matcore-source-mlir-native-fused-pair-binding-v1"
            seal = sha256(f"{len(domain)}:{domain}{len(prefix)}:{prefix}".encode()).hexdigest()
            m["binding_sha256"] = "stale" if fault == "seal" else seal
            m["candidate_soname"] = "libmdslc-pattern-"+seal+".so"
            (root/m["candidate_soname"]).write_text("new" if new else "old")
            m["dso_sha256"] = sha(root/m["candidate_soname"])
            (root/"source-pattern.manifest").write_text(serialize(m))
        with TemporaryDirectory() as tmp:
            old, new = Path(tmp)/"C", Path(tmp)/"D"
            write(old, False)
            write(new, True)
            po.bundles(old,new,sha)
            for fault in ("semantic","region_control_llvm","kit","seal","recipe"):
                write(new,True,fault)
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    po.bundles(old,new,sha)

    def test_fusion_protocol(self):
        # Independent enumeration: never derive the test oracle from the
        # runner's launch table or fabricate a completed second block.
        observed = []
        latencies = {"A": 2100, "B": 1450, "C": 2000, "D": 1500}
        for block in range(2):
            for i, order in enumerate(("ABDC", "BCAD", "CDBA", "DACB")):
                for label in order:
                    ns, token = latencies[label], f"{len(observed):032x}"
                    records = [{"launch_token": token, "sample": j, "warmup": j == 0,
                                "calls": 8192, "verified_calls": 8192, "cpu": 2,
                                "wall_ns": ns * 8192} for j in range(6)]
                    observed.append({"label": label, "block": block, "group": 4*block+i,
                                     "launch_token": token, "samples": records[1:],
                                     "warmup": records[0], "ns_per_call": ns})
        def result(rows):
            return analyze(rows, ("A", "B", "C", "D"), fusion=True)
        ratios = result(observed)["comparisons"]
        # Original observable-C main takes only cell/CPU. Validate its actual
        # captured argv, order, return code and stdout, not a child nonce.
        avx = deepcopy(observed)
        commands, out = [], Path("/fresh")
        for row in avx:
            del row["launch_token"]
            records = [row["warmup"], *row["samples"]]
            for r in records:
                del r["launch_token"]
            row["command_index"] = len(commands)
            commands.append({"argv":["taskset","-c","2",str(out/row["label"]),"0","2"],
                             "returncode":0, "stdout":"\n".join(map(json.dumps, records))+"\n"})
        def score(items, captures=commands):
            return analyze(items, ("A","B","C","D"), avx2=True, commands=captures, output=out, cell=0, pinned_cpu=2)
        self.assertEqual(score(avx)["comparisons"], ratios)
        with self.assertRaises(ValueError):
            analyze(avx, ("A","B","C","D"), avx2=True, commands=commands, output=out, cell=1, pinned_cpu=2)
        for fault in ("partial", "wrong-order", "replayed-stdout", "spliced-sample", "failed", "wrong-cell", "reused-index"):
            bad, captures = deepcopy(avx), deepcopy(commands)
            if fault == "partial": bad.pop()
            elif fault == "wrong-order": bad[0], bad[1] = bad[1], bad[0]
            elif fault == "replayed-stdout": captures[0]["stdout"] = captures[1]["stdout"]
            elif fault == "spliced-sample": bad[0]["samples"][0]["wall_ns"] += 1
            elif fault == "failed": captures[0]["returncode"] = 1
            elif fault == "wrong-cell": captures[0]["argv"][4] = "1"
            else: bad[1]["command_index"] = bad[0]["command_index"]
            with self.subTest(fault=fault), self.assertRaises(ValueError): score(bad, captures)
        for comparison in ("C/A", "D/B", "B/A", "D/C"):
            a,b = comparison.split("/")
            self.assertEqual(ratios[comparison]["ratios"], [latencies[a]/latencies[b]] * 8)
        self.assertEqual(ratios["B/A"]["verdict"], "lower_latency_within_protocol")
        self.assertEqual(ratios["D/B"]["verdict"], "no_demonstrated_directional_separation")
        for broken in (observed[:-1], observed[:16]*2, [observed[1],observed[0],*observed[2:]]):
            with self.assertRaises(ValueError):
                result(broken)
        for change in ("duplicate_process", "replayed_sample", "duplicate_sample", "missing_sample",
                       "wrong_cell", "unverified", "summary"):
            broken = deepcopy(observed)
            if change == "duplicate_process":
                broken[1] = {**broken[0], "label": broken[1]["label"]}
            elif change == "replayed_sample":
                broken[1]["samples"][2] = broken[0]["samples"][2]
            elif change == "duplicate_sample":
                broken[0]["samples"][2] = broken[0]["samples"][1]
            elif change == "missing_sample":
                broken[0]["samples"].pop()
            elif change == "wrong_cell":
                broken[0]["samples"][0]["calls"] = 256
            elif change == "unverified":
                broken[0]["samples"][0]["verified_calls"] -= 1
            else:
                broken[0]["ns_per_call"] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                result(broken)

    def test_forced_policy_in_reachable_shell(self):
        scalar = ("00000000000043e0 <shell>:\n 4415: movb $0x2,-0x29(%rbp)\n"
                  " 4419: movzbl -0x29(%rbp),%esi\n 441d: lea -0x2f0(%rbp),%rdi\n"
                  " 4424: call 4980 <_ZN7matcore5mdslc7runtime14closed_host_v112SessionAbiV2C2ENS2_7OptionsE>")
        wide = scalar.replace("$0x2,", "$0x7,")
        self.assertEqual(shell_request(scalar, {"shell"}, False), "shell")
        self.assertEqual(shell_request(wide, {"shell"}, True), "shell")
        for bad in (scalar, wide.replace("movzbl -0x29", "movzbl -0x28"),
                    wide.replace("%esi","%edi"), wide.replace("<shell>", "<dead>"),
                    wide.replace("OptionsE","OtherE"), wide+"\n\n"+wide):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                shell_request(bad, {"shell"}, True)

    def test_shim_protocol_completeness(self):
        observed = [{"label": label, "group": group, "ns_per_call": 1800 if label == "E" else 2000,
                     "samples": [{"wall_ns": 1_800_000 if label == "E" else 2_000_000, "calls": 1000} for _ in range(5)]}
                    for group in range(4) for label in ("CEEC" if group % 2 == 0 else "ECCE")]
        r = analyze(observed, ("C", "E"))
        self.assertEqual(len(r["comparisons"]["E/C"]["ratios"]), 8)
        self.assertEqual(r["comparisons"]["E/C"]["verdict"], "lower_latency_within_protocol")
        for partial in ([], observed[:-1], [r for r in observed if r["label"] == "C"]):
            with self.assertRaises(ValueError):
                analyze(partial, ("C", "E"))
        swapped = [observed[1], observed[0], *observed[2:]]
        with self.assertRaises(ValueError):
            analyze(swapped, ("C", "E"))
        observed[0] = {**observed[0], "ns_per_call": 1}
        with self.assertRaises(ValueError):
            analyze(observed, ("C", "E"))

    def test_consistent_lower_latency(self):
        r = analyze(rows(), ("A", "C"))
        self.assertTrue(r["stability_pass"])
        self.assertEqual(r["comparisons"]["C/A"]["verdict"], "lower_latency_within_protocol")

    def test_schedule_protocol_completeness(self):
        pairs = (("T","U"),("V","W"),("T","V"),("U","W"),("C","U"))
        observed = [{"label": label, "group": group, "ns_per_call": 2000,
                     "samples": [{"wall_ns": 2_000_000, "calls": 1000} for _ in range(5)]}
                    for group in range(20) for a,b in [pairs[(group % 10)//2]]
                    for label in ((a,b,b,a) if group % 2 == 0 else (b,a,a,b))]
        result = analyze(observed, ("C","T","U","V","W"))
        self.assertEqual(len(result["comparisons"]), 5)
        for comparison in result["comparisons"].values():
            self.assertEqual(len(comparison["ratios"]), 8)
            self.assertEqual(comparison["verdict"], "no_demonstrated_directional_separation")
        with self.assertRaises(ValueError):
            analyze(observed[:-1], ("C","T","U","V","W"))

    def test_higher_latency_is_not_discarded(self):
        self.assertEqual(analyze(rows(c=2_400_000), ("A", "C"))["comparisons"]["C/A"]["verdict"],
                         "higher_latency_within_protocol")

    def test_raw_spread_not_hidden_by_process_mean(self):
        observed = rows()
        observed[1]["samples"][0]["wall_ns"] = 3_000_000
        r = analyze(observed, ("A", "C"))
        self.assertFalse(r["stability_pass"])
        self.assertEqual(r["comparisons"]["C/A"]["verdict"], "INCONCLUSIVE")

    def test_floor_does_not_drop_small_sample(self):
        observed = rows()
        observed[0]["samples"][0]["wall_ns"] = 900_000
        self.assertFalse(analyze(observed, ("A", "C"))["floor_pass"])

    def test_equal_is_not_equivalence(self):
        self.assertEqual(analyze(rows(c=2_000_000), ("A", "C"))["comparisons"]["C/A"]["verdict"],
                         "no_demonstrated_directional_separation")


if __name__ == "__main__":
    unittest.main()
