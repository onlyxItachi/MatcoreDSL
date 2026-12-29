#!/usr/bin/env python3
"""Compare runtime-count coordinate packing with the original loop on identical inputs."""
from functools import partial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CELLS, ORDER, compare, prepare

if __name__ == "__main__":
    compare(__doc__, HERE, ["advanceN.mdsl", "advanceR.mdsl", "spatial.py"],
            partial(prepare, spatial=True), CELLS,
            [row.translate(str.maketrans("NF", "UV")) for row in ORDER],
            "libadvance", runtime_arg=True, consumer_flags=("-DMDSLC_TEMPORAL_VECTORIZE",))
