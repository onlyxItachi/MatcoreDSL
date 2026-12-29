#!/usr/bin/env python3
"""Replay a trusted local right-edge trial; no compiler, linker or program invocation.

Supply the report SHA256 from the original run. All pinned paths must
still match. Do not use these checks to trust someone else's artifacts.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CELLS, ORDER, SLICE_ORDER, carry_sites, inspect, require, schedule, source
from installed_replay import paired, recover_trial


def verify(arm, lib, pattern, data):
    sites = carry_sites(arm)
    unit = lib.parent / "source" / f"propagate{arm}.mdsl"
    require(str(unit) in data["files"] and unit.read_bytes() == source(arm), "source mismatch")
    require(pattern["optimization"] == schedule(arm) and
            pattern.get("sliced_iteration_sites") == ("3" if arm == "S" else None) and
            pattern.get("carried_reduction_frontiers") == sites, "wrong fold coverage")
    require(pattern["provider_sha256"] == "none" and
            not any(Path(p).name.startswith("libopenblas") for p in data["check"]["mappings"]),
            "unexpected provider")
    inspect(arm, lib)


def summarize(root, digest, *, sliced=False):
    order = SLICE_ORDER if sliced else ORDER
    recover_trial(root, digest, CELLS, order, "propagate", verify)
    contrasts = ("KR", "FM", "RM", "KF", "RC", "KC", "MC", "FC", "CD", "KD", "FD")
    if sliced:
        contrasts = ("SK", "SR", "KR", "KF", "SF", "RC", "KC", "SC", "FC", "CD", "SD", "FD")
    return paired(root, digest, CELLS, order, contrasts, Path(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--sliced", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root.resolve(strict=True), args.report_sha256, sliced=args.sliced), indent=2))
