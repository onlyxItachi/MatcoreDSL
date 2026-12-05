#!/usr/bin/env python3
"""Falsify timing interpretation without executing or measuring a compiler."""
import unittest
from run import analyze


def rows(a=2_000_000, c=1_800_000):
    return [{"label": label, "group": group,
             "ns_per_call": ns/1000,
             "samples": [{"wall_ns": ns, "calls": 1000} for _ in range(5)]}
            for group in range(4) for label, ns in (("A", a), ("C", c))]


class AnalysisTests(unittest.TestCase):
    def test_consistent_lower_latency(self):
        r = analyze(rows(), ("A", "C"))
        self.assertTrue(r["stability_pass"])
        self.assertEqual(r["comparisons"]["C/A"]["verdict"], "lower_latency_within_protocol")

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
