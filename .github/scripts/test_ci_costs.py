"""Small synthetic receipts: no Git, GitHub, compiler or clock access."""
from pathlib import Path
import runpy
import unittest


summarize = runpy.run_path(str(Path(__file__).with_name("ci_costs.py")))["summarize"]
SHA = "a" * 40
METRIC = "time_to_last_listed_success_s"


def time(s):
    return f"2026-12-29T00:00:{s:02d}Z"


def run(*jobs, **changes):
    info = dict(a=1, i=1, h=SHA, e="push", n="ci", c="success", pr=181, t=time(0))
    return [info | changes, list(jobs)]


def job(i, name="test", attempt=1, created=2, start=4, finish=14, conclusion="success"):
    return [i, name, SHA, attempt, time(created), time(start), time(finish), "completed",
            conclusion, ["ubuntu-24.04"], [[1, "Test", time(start), time(finish), conclusion]]]


def report(*runs):
    return summarize({"schema": "mdslc.actions.v1", "runs": list(runs)})


class Accounting(unittest.TestCase):
    def test_separate_index_clock_preserves_setup_total_and_failure(self):
        install = "Install the audited compiler tuple"
        old, split = job(1), job(2)
        old[-1][0][1] = install
        split[-1] = [[1, "Update Noble package indexes", time(4), time(11), "success"],
                     [2, install, time(11), time(14), "success"]]
        self.assertEqual(report(run(old))["totals"], report(run(split))["totals"])
        split[-1][0][-1] = "failure"
        self.assertIsNone(report(run(split))["prs"][0][METRIC])

    def test_no_runner_before_supersession_is_not_computation(self):
        # #209 job 162860917839: runner_id=0, no steps. GitHub supplied
        # timestamps covering the 30 s wait all the same.
        waiting = job(2, "plan", created=5, start=5, finish=35, conclusion="cancelled")
        waiting[-1] = []
        result = report(run(job(1), waiting, c="cancelled"))
        self.assertEqual(result["totals"]["runner_s"], 10)
        self.assertEqual(result["totals"]["unmeasured_jobs"], 1)
        self.assertIsNone(result["prs"][0][METRIC])

    def test_skipped_placeholder_can_end_before_its_creation(self):
        # #208 jobs 162860491531 and 162860492817: no steps or runner,
        # completed_at one second before created_at and started_at.
        skipped = job(2, "not scheduled", created=6, start=6, finish=5, conclusion="skipped")
        skipped[-1] = []
        result = report(run(job(1), skipped))
        self.assertEqual(result["totals"]["skipped_jobs"], 1)
        self.assertEqual(result["totals"]["runner_s"], 10)
        self.assertEqual(result["totals"]["jobs"], 1)
        self.assertIsNone(result["prs"][0][METRIC])

    def test_retry_reorders_rows_but_retains_actual_work_and_failure(self):
        result = report(run(job(3, attempt=2, created=20),
                            job(4, "build", 2, 20, 25, 40),
                            job(1), job(2, "build", conclusion="failure"), a=2))
        totals = result["totals"]
        self.assertEqual(result["runs"][0]["copies"], {3: 1})
        self.assertEqual([totals[k] for k in ("jobs", "retry_jobs", "unsuccessful_jobs")], [3, 1, 1])
        self.assertEqual([totals[k] for k in ("runner_s", "queue_s", "first_dispatch_s")], [35, 9, 4])
        self.assertEqual(result["prs"][0][METRIC], 40)

    def test_negative_queue_requires_exact_proof_in_same_run(self):
        for index, value in [(1, "other"), (2, "b"*40), (5, time(5)), (6, time(13)),
                             (7, "queued"), (8, "failure"), (9, ["other"]), (10, [])]:
            copy = job(2, attempt=2, created=20)
            copy[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                report(run(job(1), copy, a=2))
        with self.assertRaises(ValueError):
            report(run(job(1)), run(job(2, attempt=2, created=20), i=2, a=2))

    def test_parallel_runs_are_not_a_serial_wall_clock_or_shared_across_heads(self):
        other = job(3)
        other[2] = "b"*40
        result = report(run(job(1)), run(job(2), i=2, e="pull_request", t=time(1)),
                        run(other, h=other[2], i=3, c="queued"))
        self.assertEqual(result["totals"]["runner_s"], 30)
        self.assertEqual([p[METRIC] for p in result["prs"]], [14, None])
        self.assertEqual([r[METRIC] for r in result["runs"]], [14, 13, None])

    def test_non_success_and_incomplete_attempts_have_no_success_latency(self):
        pending = job(1)
        pending[5:9] = [None, None, "queued", None]
        pending[10] = []
        failed_step = job(1)
        failed_step[10][0][4] = "failure"
        partial = run(job(1), job(2, "build"), job(3, attempt=2, created=20, start=23, finish=35), a=2)
        for row in (run(), run(pending), run(failed_step), run(job(1), c="queued"),
                    run(job(1, conclusion="cancelled")), run(job(1), a=2), partial):
            with self.subTest(row=row):
                result = report(row)
                self.assertIsNone(result["runs"][0][METRIC])
                self.assertIsNone(result["prs"][0][METRIC])
        self.assertEqual(report(run(pending))["totals"]["incomplete_jobs"], 1)
        self.assertEqual(report(run(job(1, conclusion="cancelled")))["totals"]["runner_s"], 10)

    def test_ambiguous_identity_and_malformed_times(self):
        malformed = job(1)
        malformed[4] = "2026-12-29T00:00:02"
        for rows in ([run(job(1)), run(job(2))], [run(job(1), job(2))],
                     [run(job(1)), run(job(1), i=2)], [run(job(1, finish=3))],
                     [run(job(1), t=time(3))], [run(malformed)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                report(*rows)

    def test_phases_partition_time_without_guessing_skips_or_overlaps(self):
        row = job(1, finish=24)
        names = ["Set up job", "Build", "Test", "Test focused in-process ASan+UBSan scope",
                 "Build and check something new", "Install system dependencies"]
        row[10] = [[i, name, time(2*i+2), time(2*i+4), "success"] for i, name in enumerate(names, 1)]
        row[10][-1][-1] = "skipped"
        counts = report(run(row))["totals"]
        self.assertEqual([counts[k] for k in ("setup_s", "build_s", "test_s", "mixed_s",
                                               "other_s", "unallocated_s")], [2, 2, 2, 2, 2, 10])
        row[10][1][2] = time(5)
        counts = report(run(row))["totals"]
        self.assertEqual((counts["unallocated_s"], counts["unpartitioned_jobs"]), (20, 1))
        row[10][2][3] = time(7)
        with self.assertRaises(ValueError):
            report(run(row))


if __name__ == "__main__":
    unittest.main()
