"""Select CI work using the checked event commit, never truncated path lists."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path


# Reviewed inputs, not a general Markdown rule. Remove a file from this set
# before a compiler, test, packaging or benchmark step starts consuming it.
PROSE = {
    b"AGENTS.md",
    b"docs/mdslc/CURRENT_STATE.md",
    b"docs/mdslc/MATHEMATICAL_EXPANSION_DIRECTION_V1.md",
    b"docs/mdslc/ROADMAP.md",
    b"docs/mdslc/THREE_LEVEL_INTENT_V1.md",
    b"docs/mdslc/CI_ROUTING_V1.md",
}
FEATURE = re.compile(r"refs/heads/(?:beta|ci|docs|examples|feat|fix|perf|refactor|test)/mdslc-[a-z0-9_.-]+")


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("invalid GitHub commit")
    return value


def tree(commit):
    return sha(git("rev-parse", "--verify", sha(commit) + "^{tree}").decode().strip())


def is_text(blob):
    if int(git("cat-file", "-s", blob)) > 512 * 1024:
        return False
    try:
        text = git("cat-file", "blob", blob).decode("utf-8")
    except UnicodeDecodeError:
        return False
    return bool(text.strip()) and all(c in "\n\r\t" or c.isprintable() for c in text)


def prose_only(base, preview):
    # Compare *all* changes against the event base. Disabled renames expose
    # the deletion, not just the possibly allowlisted destination.
    raw = git("diff-tree", "-r", "-z", "--no-commit-id", "--no-ext-diff",
              "--ignore-submodules=none", "--no-abbrev", "--no-renames", base, preview, "--")
    if not raw or not raw.endswith(b"\0"):
        return False
    fields = raw[:-1].split(b"\0")
    if len(fields) % 2:
        return False
    for header, path in zip(fields[::2], fields[1::2]):
        if path not in PROSE:
            return False
        before, after, old, new, status = header.decode("ascii").split()
        if after != "100644" or (status, before) not in {("A", ":000000"), ("M", ":100644")}:
            return False
        if not is_text(new) or (status == "M" and not is_text(old)):
            return False
    return True


def classify(event, payload, commit, ref, protected):
    commit = sha(commit)
    if git("rev-parse", "HEAD").decode().strip() != commit or git("status", "--porcelain"):
        raise ValueError("wrong or dirty event checkout")
    merged = tree(commit)
    print(f"event={event} commit={commit} tree={merged}")
    if event == "pull_request":
        pr = payload["pull_request"]
        head, base = sha(pr["head"]["sha"]), sha(pr["base"]["sha"])
        parents = [p[7:].decode("ascii") for p in git("cat-file", "commit", commit)
                   .split(b"\n\n", 1)[0].splitlines() if p.startswith(b"parent ")]
        if parents != [base, head] or ref != f"refs/pull/{pr['number']}/merge":
            raise ValueError("expected the pull request event's exact merge checkout")
        print(f"base={base} tree={tree(base)} head={head} tree={tree(head)}")
        if tree(head) != merged:
            # Local reusable workflows come from the caller (the preview),
            # even in jobs that check out the PR head. Never label a build
            # with a different recipe as qualification of that head.
            if git("diff", "--name-only", "-z", "--no-ext-diff", "--no-renames",
                   "--ignore-submodules=none", head, commit, "--", ".github"):
                raise ValueError("CI definitions differ: merge the current base into the head first")
            return "both"
        return "prose" if prose_only(base, commit) else "full"
    if event == "push":
        # A deleted branch can use the default checkout. Retain the push
        # identity separately; that run is not a main publication receipt.
        print("push=" + json.dumps({k: payload.get(k) for k in ("ref", "before", "after", "deleted")}))
        default = payload.get("repository", {}).get("default_branch")
        if (protected == "false" and FEATURE.fullmatch(ref)
                and payload.get("deleted") is False and payload.get("after") == commit
                and payload.get("ref") == ref and isinstance(default, str) and default.strip()
                and ref != "refs/heads/" + default):
            return "branch"
        return "post"
    if event in ("workflow_dispatch", "merge_group"):
        return "full"
    raise ValueError("unexpected event")


def verdict(event, needs):
    route = needs["plan"]
    mode = route["outputs"].get("mode")
    allowed = {"pull_request": {"prose", "full", "both"}, "push": {"branch", "post"},
               "workflow_dispatch": {"full"}, "merge_group": {"full"}}
    if route["result"] != "success" or mode not in allowed[event]:
        raise ValueError("missing or invalid plan")
    wanted = {"plan"}
    if mode not in ("prose", "branch"):
        wanted.update(("build-and-test", "native", "windows"))
    if mode in ("both", "full"):
        wanted.add("arm")
    if mode == "both":
        wanted.update(("merge-native", "merge-windows"))
    all_jobs = {"plan", "build-and-test", "native", "windows", "arm", "merge-native", "merge-windows"}
    results = {k: job["result"] for k, job in needs.items()}
    print(f"event={event} route={mode} results={results}")
    if results != {k: "success" if k in wanted else "skipped" for k in all_jobs}:
        raise ValueError("missing, failed, unexpected or skipped checks")


if __name__ == "__main__":
    event = os.environ["GITHUB_EVENT_NAME"]
    if sys.argv[1:] == ["plan"]:
        mode = classify(event, json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes()),
                        os.environ["GITHUB_SHA"], os.environ["GITHUB_REF"],
                        os.environ.get("GITHUB_REF_PROTECTED"))
        print("route=" + mode)
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
            print("mode=" + mode, file=out)
    elif sys.argv[1:] == ["verdict"]:
        verdict(event, json.loads(os.environ["RESULTS"]))
    else:
        sys.exit("expected plan or verdict")
