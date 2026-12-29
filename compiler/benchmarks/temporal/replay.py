#!/usr/bin/env python3
"""Read a retained local temporal study. Never launches the measured program.

Pass the report digest from your original receipt, not one inferred during
replay. All absolute paths (including the SDK and machine) must still match.
This checks self-consistency of a trusted run, not provenance of foreign files.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CELLS, ORDER, require
from installed_replay import paired, recover_trial


def recover(root, digest, specialized, spatial=False, seeds=False):
    require(sum((specialized, spatial, seeds)) <= 1, "choose one study")
    order = ([row.translate(str.maketrans("NFL", "PVB")) for row in ORDER] if seeds else
             [row.translate(str.maketrans("NF", "UV")) for row in ORDER] if spatial else
             [row.replace("N", "U") for row in ORDER] if specialized else ORDER)

    def verify(arm, lib, pattern, data):
        pins = data["files"]
        opts = {"F": "fuse-map-chain", "U": "unroll-iterate", "V": "vectorize-iterate",
                "P": "vectorize-iterate"}
        require(pattern["optimization"] == opts.get(arm, "none"), "wrong schedule")
        require(pattern.get("unrolled_iteration_sites") == ("2:4" if arm == "U" else None),
                "wrong specialization")
        require(pattern.get("vectorized_iteration_sites") == ("2" if arm in "PV" else None),
                "wrong coordinate schedule")
        require(pattern.get("borrowed_tensor_reads") == ("1:2" if arm in "PB" else None),
                "wrong seed loan")
        mapped = {p: v for p, v in data["check"]["mappings"].items()
                  if Path(p).name.startswith("libopenblas")}
        expected = {p: v for p, v in pins.items() if Path(p).name.startswith("libopenblas")}
        require((seeds or not expected) and len(expected) <= 1 and mapped == expected and
                pattern["provider_sha256"] == next(iter(expected.values()), "none"),
                "unexpected provider")

    return recover_trial(root, digest, CELLS, order, "advance", verify)


def summarize(root, digest, specialized, spatial=False, seeds=False):
    _, order = recover(root, digest, specialized, spatial, seeds)
    pairs = ("UL", "UF", "RL", "LF", "RF") if specialized else ("LF", "RL", "FN", "LN", "RN", "RF")
    if seeds:
        pairs = ("PV", "BR", "PB", "VR", "PR")
    if spatial:
        pairs = ("VR", "UL", "RL", "VU")
    return paired(root, digest, CELLS, order, pairs, Path(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-sha256", required=True)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--specialized", action="store_true")
    study.add_argument("--spatial", action="store_true")
    study.add_argument("--seeds", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root.resolve(strict=True), args.report_sha256, args.specialized,
                               args.spatial, args.seeds),
                     indent=2))
