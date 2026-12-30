"""Small real CTest runs. No compiler builds, installations or SDK access."""
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().with_name("ci_paired_clients.py")
ci = runpy.run_path(str(SCRIPT))
SELECTOR = r"^(driver\.typed_math_.*|serial|driver\.mlir_native_avx2)$"


class Pairing(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.matrix = self.root / "matrix.py"
        self.serial = self.root / "serial.py"
        tests = []
        for op in sorted(ci["CLIENTS"]):
            script = self.root / (op + ".py")
            script.write_text("pass\n")
            for suffix in ("", ci["SDK"]):
                name = ci["PREFIX"] + op + suffix
                lock = "mdslc_sdk_install" if suffix else "mdslc_direct_client"
                timeout = 240 if suffix and op in ci["SHORT_SDK"] else 600
                args = (f'--cmake cmake --install-build "{self.root}" --bindir bin' if suffix else
                        f'--driver "{self.root}/bin/mdslc-region"')
                tests += [f'add_test({name} "{sys.executable}" "{script}" {args})',
                          f"set_tests_properties({name} PROPERTIES LABELS mdslc_ci_pair "
                          f"RESOURCE_LOCK {lock} TIMEOUT {timeout})"]
        self.serial.write_text("pass\n")
        (self.root / "CTestTestfile.cmake").write_text("\n".join(tests + [
            f'add_test(serial "{sys.executable}" "{self.serial}")',
            f'add_test(driver.mlir_native_avx2 "{sys.executable}" -c "exit(77)")',
            "set_tests_properties(driver.mlir_native_avx2 PROPERTIES SKIP_RETURN_CODE 77)",
            f'add_test(outside "{sys.executable}" -c "exit(1)")',
        ]) + "\n")
        self.cmd = ["ctest", "--test-dir", str(self.root), "-R", SELECTOR]
        self.all = ci["inventory"](self.cmd)
        self.rest = ci["inventory"](self.cmd + ["-LE", ci["LABEL"]])
        self.pairs = ci["inventory"](self.cmd + ["-L", ci["LABEL"]])

    def test_exact_partition(self):
        check = ci["validate"]
        self.assertEqual((len(self.all), len(self.rest), len(self.pairs)), (40, 2, 38))
        check(self.all, self.rest, self.pairs, self.root)
        for serial in ({}, self.rest | self.pairs):
            with self.assertRaises(ValueError):
                check(self.all, serial, self.pairs, self.root)
        key = "driver.typed_math_matrix_installed_relocated"
        command, props = self.pairs[key]
        for change in ({"RESOURCE_LOCK": ["other"]}, {"TIMEOUT": 600}, {"RUN_SERIAL": True},
                       {"DISABLED": True}, {"WILL_FAIL": True}, {"PASS_REGULAR_EXPRESSION": [".*"]},
                       {"SKIP_RETURN_CODE": 77}, {"FIXTURES_REQUIRED": ["f"]}):
            modified = self.pairs | {key: (command, props | change)}
            with self.assertRaises(ValueError):
                check(self.rest | modified, self.rest, modified, self.root)

    def test_producer_path_and_uniqueness(self):
        for suffix, flag in (("", "--driver"), (ci["SDK"], "--install-build")):
            key = "driver.typed_math_gemv" + suffix
            cmd, props = self.pairs[key]
            wrong = cmd.copy()
            wrong[cmd.index(flag) + 1] += ".stale"
            for bad in (wrong, cmd + [flag + "=old"], cmd + [flag, "other"], cmd + [flag[:4], "other"]):
                changed = self.pairs | {key: (bad, props)}
                with self.assertRaises(ValueError):
                    ci["validate"](self.rest | changed, self.rest, changed, self.root)

    def exercise(self, failure=""):
        p = subprocess.run([sys.executable, "-IB", SCRIPT, self.root, SELECTOR],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(p.returncode == 0, not failure, p.stdout)
        self.assertIn("Hardware skip (not a pass)", p.stdout)
        self.assertIn("38/38 Test", p.stdout)
        if failure:
            self.assertIn(failure + ": CTest exited", p.stdout)

    def test_success(self):
        self.exercise()

    def test_serial_failure_does_not_hide_paired_results(self):
        self.serial.write_text("raise SystemExit(1)\n")
        self.exercise("serial")

    def test_paired_failure_propagates(self):
        self.matrix.write_text("raise SystemExit(1)\n")
        self.exercise("paired")

    def test_bad_receipts(self):
        p = self.root / "results.xml"
        for case in ('', '<testcase name="serial" status="run"/>' * 2,
                     '<testcase name="serial" status="notrun"><skipped/></testcase>',
                     '<testcase name="serial" status="run"><failure/></testcase>'):
            p.write_text(f"<testsuite>{case}</testsuite>")
            with self.assertRaises(ValueError):
                ci["check_report"](p, {"serial": ()})


if __name__ == "__main__":
    unittest.main()
