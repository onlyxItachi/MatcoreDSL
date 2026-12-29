#!/usr/bin/env python3
"""Contrast optional static recurrence expansion with the same literal step carried in SCF."""
from functools import partial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CELLS, ORDER, compare, prepare

if __name__ == "__main__":
    compare(__doc__, HERE, ["advanceN.mdsl", "advanceR.mdsl", "specialize.py"],
            partial(prepare, specialize=True), CELLS,
            [row.replace("N", "U") for row in ORDER], "libadvance", runtime_arg=True,
            consumer_flags=("-DMDSLC_TEMPORAL_SPECIALIZE",))
