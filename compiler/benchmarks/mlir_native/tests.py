#!/usr/bin/env python3
"""Falsify timing interpretation without executing or measuring a compiler."""
import unittest
import json
from pathlib import Path
from copy import deepcopy
from run import analyze, sha, shell_request, avx2_fixture, AVX2_SOURCE_SHA, AVX2_MEASURE_SHA


def rows(a=2_000_000, c=1_800_000):
    return [{"label": label, "group": group,
             "ns_per_call": ns/1000,
             "samples": [{"wall_ns": ns, "calls": 1000} for _ in range(5)]}
            for group in range(4) for label, ns in (("A", a), ("C", c))]


class AnalysisTests(unittest.TestCase):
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
