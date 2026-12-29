#!/usr/bin/env python3
"""Replay a trusted local right-edge trial; no compiler, linker or program invocation.

Supply the report SHA256 from the original run. All pinned paths must
still match. Do not use these checks to trust someone else's artifacts.
"""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CELLS, carry_sites, inspect, require, schedule, source, study_order
from installed_replay import paired, recover_trial


def verify(arm, lib, pattern, data, *, stream=False):
    if arm == "R":
        require(any(Path(p).name == "stream.py" for p in data["files"]) == stream,
                "report and --stream selection disagree")
    sites = carry_sites(arm)
    unit = lib.parent / "source" / f"propagate{arm}.mdsl"
    require(str(unit) in data["files"] and unit.read_bytes() == source(arm), "source mismatch")
    require(pattern["optimization"] == schedule(arm) and
            pattern.get("streamed_contract_sites") == ("3" if arm == "T" else None) and
            pattern.get("sliced_iteration_sites") == ("3" if arm == "S" else None) and
            pattern.get("carried_reduction_frontiers") == sites, "wrong fold coverage")
    if arm == "T":
        require(stream and pattern["pattern_parameters"] == "none;stream-columns-v1", "wrong stream study")
    require(pattern["provider_sha256"] == "none" and
            not any(Path(p).name.startswith("libopenblas") for p in data["check"]["mappings"]),
            "unexpected provider")
    inspect(arm, lib, stream=stream)


def summarize(root, digest, *, sliced=False, stream=False):
    order = study_order(sliced, stream)
    recover_trial(root, digest, CELLS, order, "propagate", partial(verify, stream=stream))
    contrasts = ("KR", "FM", "RM", "KF", "RC", "KC", "MC", "FC", "CD", "KD", "FD")
    if sliced:
        contrasts = ("SK", "SR", "KR", "KF", "SF", "RC", "KC", "SC", "FC", "CD", "SD", "FD")
    if stream:
        # Two primary, four secondary, then descriptive C++ comparisons.
        contrasts = ("TR", "TK", "TS", "SR", "SK", "KR", "RC", "KC", "TC", "SC", "CD", "TD", "SD")
    return paired(root, digest, CELLS, order, contrasts, Path(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-sha256", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sliced", action="store_true")
    modes.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root.resolve(strict=True), args.report_sha256,
                               sliced=args.sliced, stream=args.stream), indent=2))
