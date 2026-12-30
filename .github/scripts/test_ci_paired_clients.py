"""Small real CTest runs. No compiler builds, installations or SDK access."""
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().with_name("ci_paired_clients.py")
ci = runpy.run_path(str(SCRIPT))
LONG = {"retirement", "borrow_inputs", "carry_reductions"}
SELECTOR = r"^(driver\.typed_math_.*|serial|driver\.mlir_native_avx2)$"


class Pairing(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.matrix = self.root / "matrix.py"
        self.serial = self.root / "serial.py"
        self.outside = self.root / "outside.py"
        self.outside.write_text("raise SystemExit(1)\n")
        self.register(ci["CLIENTS"] | LONG)

    def register(self, clients, *, release=False):
        tests = []
        for op in sorted(clients):
            script = self.root / (op + ".py")
            script.write_text("pass\n")
            for suffix in ("", ci["SDK"]):
                name = ci["PREFIX"] + op + suffix
                lock = "mdslc_sdk_install" if suffix else "mdslc_direct_client"
                timeout = 240 if suffix and op in ci["SHORT_SDK"] else 600
                args = (f'--cmake cmake --install-build "{self.root}" --bindir bin' if suffix else
                        f'--driver "{self.root}/bin/mdslc-region"')
                policy = f"LABELS mdslc_ci_pair RESOURCE_LOCK {lock}"
                if not release and not suffix and op in LONG:
                    policy = "RUN_SERIAL TRUE"
                tests += [f'add_test({name} "{sys.executable}" "{script}" {args})',
                          f"set_tests_properties({name} PROPERTIES {policy} TIMEOUT {timeout})"]
        self.serial.write_text("pass\n")
        (self.root / "CTestTestfile.cmake").write_text("\n".join(tests + [
            f'add_test(serial "{sys.executable}" "{self.serial}")',
            f'add_test(driver.mlir_native_avx2 "{sys.executable}" -c "exit(77)")',
            "set_tests_properties(driver.mlir_native_avx2 PROPERTIES SKIP_RETURN_CODE 77)",
            f'add_test(outside "{sys.executable}" "{self.outside}")',
        ]) + "\n")
        self.cmd = ["ctest", "--test-dir", str(self.root), "-R", SELECTOR]
        self.all = ci["inventory"](self.cmd)
        self.rest = ci["inventory"](self.cmd + ["-LE", ci["LABEL"]])
        self.pairs = ci["inventory"](self.cmd + ["-L", ci["LABEL"]])

    def test_exact_partition(self):
        check = ci["validate"]
        self.assertEqual((len(self.all), len(self.rest), len(self.pairs)), (46, 5, 41))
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

    def test_only_long_sdk_moves(self):
        for op in LONG:
            name = ci["PREFIX"] + op
            sdk = name + ci["SDK"]
            self.assertIn(sdk, self.pairs)
            command, props = self.rest[name]
            rest = {k: v for k, v in self.rest.items() if k != name}
            no_sdk = {k: v for k, v in self.pairs.items() if k != sdk}
            joined = self.pairs | {name: (command, props | {
                "RUN_SERIAL": False, "RESOURCE_LOCK": ["mdslc_direct_client"]})}
            unlocked = self.rest | {name: (command, props | {"RUN_SERIAL": False})}
            for serial, clients in ((rest, self.pairs), (self.rest, no_sdk),
                                    (rest, joined), (unlocked, self.pairs)):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ci["validate"](serial | clients, serial, clients, self.root)

    def test_same_count_stale_selector(self):
        # Pair labels and the total both agree. An unpaired recipe can still
        # disappear from the scalar sanitizer gate, e.g. on a stack merge.
        self.outside.write_text("pass\n")
        required = ["frontend.mlir_native_new_proposal", "driver.mlir_native_new",
                    "driver.typed_math_new", "driver.typed_math_new_installed_relocated"]
        with (self.root / "CTestTestfile.cmake").open("a") as f:
            for name in required:
                f.write(f'add_test({name} "{sys.executable}" "{self.serial}")\n')
        for name in required:
            with self.subTest(missing=name):
                selected = (self.all.keys() | set(required) | {"outside"}) - {name}
                selector = "^(" + "|".join(sorted(selected)).replace(".", r"\.") + ")$"
                tests = ci["inventory"]([*self.cmd[:-1], selector])
                self.assertEqual(len(tests), len(self.all) + len(required))
                self.assertNotIn(name, tests)
                with self.assertRaisesRegex(ValueError, "sanitizer selector omitted.*" + name):
                    ci["run"](self.root, selector)
                self.assertFalse(list(self.root.glob("native-ctest-*")))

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
        self.assertIn("41/41 Test", p.stdout)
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

    def run_release(self, outcome, extra=""):
        self.register(ci["CLIENTS"] | LONG, release=True)
        path = self.root / "CTestTestfile.cmake"
        path.write_text(path.read_text() + """
add_test(generated_cpu.strict_isa.avx2.normal.corruption "%s" -c "print('SKIP strict ISA')")
set_tests_properties(generated_cpu.strict_isa.avx2.normal.corruption
                     PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP strict ISA")
%s
""" % (sys.executable, extra))
        p = subprocess.run([sys.executable, "-IB", SCRIPT, self.root, "--full-release"],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(p.returncode == 0, not outcome, p.stdout)
        self.assertIn("44/44 Test", p.stdout)
        self.assertIn("Hardware skip (not a pass): generated_cpu.strict_isa", p.stdout)
        if outcome:
            self.assertIn(outcome, p.stdout)

    def test_release_is_unfiltered(self):
        # 'outside' fails and must run unlike with the ASan selector.
        self.run_release("serial: CTest exited")

    def test_release_explains_both_hardware_skips(self):
        self.outside.write_text("pass\n")
        self.run_release("")

    def test_release_rejects_undeclared_hardware_cases(self):
        self.run_release("failed or missing executions: ['outside']",
                         "set_tests_properties(outside PROPERTIES SKIP_RETURN_CODE 1)")

    def test_release_requires_every_new_client(self):
        self.outside.write_text("pass\n")
        # Omit a pair even though the split still covers the inventory.
        self.register((ci["CLIENTS"] | LONG) - {"borrow_inputs"}, release=True)
        p = subprocess.run([sys.executable, "-IB", SCRIPT, self.root, "--full-release"],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unexpected paired clients", p.stdout)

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
