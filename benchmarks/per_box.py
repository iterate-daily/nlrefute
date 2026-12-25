"""Reference for tests and benchmarks: one box at a time in a plain loop.

nlrefute itself has no such path; it always bounds boxes in batches.
"""

import numpy as np

from nlrefute.alphabb import examine
from nlrefute.backend import NUMPY


def examine_per_box(tape, lo, hi, strict, root_width, xp=NUMPY):
    """Same result as ``examine`` on the whole batch, without a witness search."""
    rows = [examine(tape, lo[k : k + 1], hi[k : k + 1], strict, root_width, None, xp)[:4] for k in range(len(lo))]
    return tuple(np.concatenate(column) for column in zip(*rows))
