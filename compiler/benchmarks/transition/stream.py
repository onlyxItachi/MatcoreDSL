#!/usr/bin/env python3
"""Compare streamed columns with full-state and row-local strict right multiplication."""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CELLS, HERE, STREAM_ORDER, compare, prepare


if __name__ == "__main__":
    compare(__doc__, HERE, ["propagateR.mdsl", "stream.py"], partial(prepare, stream=True),
            CELLS, STREAM_ORDER, "libpropagate", runtime_arg=True, consumer_flags=("-DSTUDY_STREAM",))
