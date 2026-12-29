#!/usr/bin/env python3
"""Cross one read-only seed loan with coordinate packing at a runtime trip count."""
from functools import partial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CELLS, ORDER, compare, prepare

if __name__ == "__main__":
    compare(__doc__, HERE, ["advanceN.mdsl", "advanceR.mdsl", "seeds.py"],
            partial(prepare, seeds=True), CELLS,
            [row.translate(str.maketrans("NFL", "PVB")) for row in ORDER],
            "libadvance", runtime_arg=True, consumer_flags=("-DMDSLC_TEMPORAL_SEEDS",),
            allow_openblas=True)
