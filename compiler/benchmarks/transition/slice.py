#!/usr/bin/env python3
"""Compare full and row-local recurrence with matching strict K folds."""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CELLS, HERE, SLICE_ORDER, compare, prepare


if __name__ == "__main__":
    compare(__doc__, HERE, ["propagateR.mdsl", "propagateM.mdsl", "slice.py"],
            partial(prepare, sliced=True), CELLS, SLICE_ORDER, "libpropagate",
            runtime_arg=True, consumer_flags=("-DSTUDY_SLICE",))
