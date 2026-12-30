"""Run with python3 -IB .github/scripts/test_ci_route.py on Linux."""

import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


SCRIPT = Path(__file__).resolve().with_name("ci_route.py")
FEATURE = "refs/heads/feat/mdslc-sample"
PREVIEW = "refs/pull/37/merge"


class Routes(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        # Never inherit a caller's Git directory, index, hooks or Actions files.
        self.env = dict(PATH=os.environ["PATH"], HOME=str(root), GIT_CONFIG_NOSYSTEM="1",
                        GIT_CEILING_DIRECTORIES=str(root))
        self.repo = root / "repo"
        self.repo.mkdir()
        self.event, self.output = root / "event", root / "out"
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.note = self.repo / "AGENTS.md"
        self.other = self.repo / "docs/mdslc/ROADMAP.md"
        self.other.parent.mkdir(parents=True)
        self.note.write_text("Initial text\n")
        self.base = self.commit()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, env=self.env,
                                       text=True).strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture", "--allow-empty")
        return self.git("rev-parse", "HEAD")

    def preview(self, divergent=False):
        head = self.commit()
        self.git("switch", "-q", "--detach", self.base)
        base = self.base
        if divergent:
            (self.repo / "base.cpp").write_text("int base;")
            base = self.commit()
        self.git("merge", "-q", "--no-ff", "-m", "preview", head)
        return {"pull_request": {"number": 37, "draft": True, "base": {"sha": base},
                                 "head": {"sha": head}}}

    def plan(self, expected, payload, event="pull_request", ref=PREVIEW,
             protected="false", sha=None):
        self.event.write_text(json.dumps(payload))
        self.output.write_text("prior=value\n")
        env = dict(self.env, GITHUB_EVENT_NAME=event, GITHUB_EVENT_PATH=str(self.event),
                   GITHUB_OUTPUT=str(self.output), GITHUB_SHA=sha or self.git("rev-parse", "HEAD"),
                   GITHUB_REF=ref)
        if protected is not None:
            env["GITHUB_REF_PROTECTED"] = protected
        result = subprocess.run([sys.executable, "-IB", SCRIPT, "plan"], env=env,
                                cwd=self.repo, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode == 0, expected is not None, result.stderr[-800:])
        self.assertEqual(self.output.read_text(), "prior=value\n" +
                         (f"mode={expected}\n" if expected else ""))
        if event == "push" and expected is not None:
            receipt, = (json.loads(s.removeprefix("push=")) for s in result.stdout.splitlines()
                        if s.startswith("push="))
            self.assertEqual(receipt, {k: payload.get(k) for k in ("ref", "before", "after", "deleted")})

    def test_exact_preview(self):
        self.note.write_text("Résumé\tupdated\n", encoding="utf-8")
        self.other.write_text("New prose\n")
        payload = self.preview()
        self.plan("prose", payload)
        self.plan(None, payload, ref="refs/pull/38/merge")
        self.plan(None, payload, sha=payload["pull_request"]["head"]["sha"])
        pr = payload["pull_request"]
        for field, other in (("base", "head"), ("head", "base")):
            self.plan(None, {"pull_request": {**pr, field: pr[other]}})
        self.plan(None, {"pull_request": {**pr, "base": pr["head"], "head": pr["base"]}})
        self.note.write_text("Dirty\n")
        self.plan(None, payload)

    def test_prose_on_different_trees_needs_both(self):
        self.note.write_text("Feature\n")
        self.plan("both", self.preview(divergent=True))

    def test_divergent_workflow_cannot_qualify_head(self):
        # Local reusable workflows are resolved at the merge commit. Checking
        # out the older source is not the same as running its workflow.
        self.note.write_text("Feature\n")
        head = self.commit()
        self.git("switch", "-q", "--detach", self.base)
        recipe = self.repo / ".github/workflows/ci.yml"
        recipe.parent.mkdir(parents=True)
        recipe.write_text("name: new\n")
        base = self.commit()
        self.git("merge", "-q", "--no-ff", "-m", "preview", head)
        self.plan(None, {"pull_request": {"number": 37, "base": {"sha": base},
                                         "head": {"sha": head}}})

    def test_not_proven_prose(self):
        def mixed():
            self.note.write_text("New text\n")
            (self.repo / ".github/workflows").mkdir(parents=True)
            (self.repo / ".github/workflows/ci.yml").write_text("name: changed\n")

        for name, change in {
            "empty diff": lambda: None,
            "blank": lambda: self.note.write_bytes(b" \t\n"),
            "binary": lambda: self.note.write_bytes(b"a\0b"),
            "invalid utf8": lambda: self.note.write_bytes(b"abc\xff"),
            "oversize": lambda: self.note.write_bytes(b"x" * (512 * 1024 + 1)),
            "executable": lambda: self.note.chmod(0o755),
            "symlink": lambda: self.other.symlink_to(self.note.name),
            "rename between approved names": lambda: self.note.rename(self.other),
            "unknown markdown": lambda: (self.repo / "README.md").write_text("text"),
            "odd filename": lambda: (self.repo / "AGENTS.md\n").write_text("text"),
            "mixed": mixed,
        }.items():
            with self.subTest(name=name):
                self.git("switch", "-q", "--detach", self.base)
                self.other.parent.mkdir(parents=True, exist_ok=True)
                change()
                self.plan("full", self.preview())

    def test_replaced_binary(self):
        self.note.write_bytes(b"old\0data")
        self.base = self.commit()
        self.note.write_text("Now text")
        self.plan("full", self.preview())

    def test_large_change(self):
        self.note.write_text("New text\n")
        for index in range(301):
            (self.repo / f"notes-{index}.md").write_text("Same blob\n")
        (self.repo / "z.cpp").write_text("int z;")
        self.plan("full", self.preview())

    def test_push(self):
        for ref, protected, expected in (
            (FEATURE, "false", "branch"), (FEATURE, "true", "post"),
            (FEATURE, "", "post"), (FEATURE, None, "post"),
            ("refs/heads/main", "false", "post"),
            ("refs/heads/release/mdslc-v1", "false", "post"),
            ("refs/tags/v1", "false", "post"), (FEATURE + "/more", "false", "post"),
        ):
            with self.subTest(ref=ref, protected=protected):
                push = dict(ref=ref, after=self.base, deleted=False,
                            repository={"default_branch": "main"})
                self.plan(expected, push, "push", ref, protected)

    def test_incomplete_or_conflicting_push(self):
        push = dict(ref=FEATURE, after=self.base, deleted=False, repository={"default_branch": "main"})
        for change in ({"ref": "refs/heads/main"}, {"after": "0" * 40},
                       {"deleted": True}, {"deleted": None}, {"deleted": 0},
                       {"repository": {"default_branch": "feat/mdslc-sample"}},
                       {"repository": {"default_branch": ""}},
                       {"repository": {"default_branch": "  "}},
                       {"repository": {"default_branch": None}}):
            with self.subTest(change=change):
                self.plan("post", {**push, **change}, "push", FEATURE)

    def test_branch_deletion_is_not_a_main_publication(self):
        # A branch deletion can share HEAD and GITHUB_REF with main.
        # Keep the conservative route but distinguish the original event.
        self.plan("post", dict(ref=FEATURE, before=self.base, after="0" * 40, deleted=True,
                               repository={"default_branch": "main"}), "push", "refs/heads/main")

    def test_other_events(self):
        self.plan("full", {}, "workflow_dispatch", FEATURE)
        self.plan("full", {}, "merge_group", "refs/heads/gh-readonly-queue/main/pr-37")
        self.plan(None, {}, "unexpected", FEATURE)


class Verdict(unittest.TestCase):
    def test_exact_needs(self):
        verdict = runpy.run_path(str(SCRIPT))["verdict"]
        post = {"build-and-test", "native", "windows"}
        full = post | {"arm"}
        both = full | {"merge-native", "merge-windows"}
        for event, mode, required in (
            ("push", "branch", set()), ("push", "post", post),
            ("pull_request", "prose", set()), ("pull_request", "full", full),
            ("pull_request", "both", both), ("workflow_dispatch", "full", full),
            ("merge_group", "full", full),
        ):
            needs = {job: {"result": "success" if job in required else "skipped"}
                     for job in both}
            needs["plan"] = {"result": "success", "outputs": {"mode": mode}}
            with self.subTest(event=event, mode=mode), redirect_stdout(io.StringIO()):
                verdict(event, needs)
                for job, original in needs.items():
                    missing = needs.copy()
                    del missing[job]
                    self.assertRaises((KeyError, ValueError), verdict, event, missing)
                    for result in ("success", "failure", "cancelled", "skipped"):
                        if result != original["result"]:
                            changed = {**needs, job: {**original, "result": result}}
                            with self.subTest(job=job, result=result):
                                self.assertRaises(ValueError, verdict, event, changed)
                extra = {**needs, "extra": {"result": "skipped"}}
                self.assertRaises(ValueError, verdict, event, extra)
                for invalid in ({}, {"mode": "branch" if event != "push" else "prose"}):
                    bad = {**needs, "plan": {"result": "success", "outputs": invalid}}
                    self.assertRaises(ValueError, verdict, event, bad)


if __name__ == "__main__":
    unittest.main()
