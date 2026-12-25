"""Time the bounding of boxes: per-box loop, batched NumPy, batched torch.

    python benchmarks/backends.py [--queries DIR 756 124 ...] [--device cpu] [--out FILE]

Two measurements, both single-threaded:

* bound: one call of the search kernel on random sub-boxes of a problem, for
  growing numbers of boxes
* search: the whole alpha-BB search (without the final re-check) on SMT-LIB files

The best of several interleaved runs is reported, which filters out most of the
noise from other programs.  The per-box loop is the same NumPy code called with
one box at a time, so it shows the cost of not batching array code; it says
nothing about a solver written in a compiled language.
"""

# ruff: noqa: E402 - the thread limits must be set before NumPy is imported
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from per_box import examine_per_box

from nlrefute.alphabb import branch_and_bound, examine
from nlrefute.backend import BackendError, get_backend
from nlrefute.bounds import derive_box, split_bounds
from nlrefute.classify import variables_of
from nlrefute.jets import Tape
from nlrefute.solve import _collect

SYNTHETIC = {
    "polynomial (3 variables)": """x^4*y - 3*x*y^2*z + z^3 + 2 <= 0, x*y*z - x^2 + 0.5 <= 0,
        -2 <= x <= 2, -2 <= y <= 2, -2 <= z <= 2""",
    "transcendental (4 variables)": """sin(x*y) + exp(z/2)*cos(w) - 0.3 <= 0, atan2(y + 3, x) + sqrt(z + 3)*w <= 0,
        -2 <= x <= 2, -2 <= y <= 2, -2 <= z <= 2, -2 <= w <= 2""",
}


class Problem:
    def __init__(self, text):
        (branch,) = _collect(text, None, "yx").branches()
        constraints = list(dict.fromkeys(branch))
        self.variables = variables_of(constraints)
        self.lo, self.hi = derive_box(constraints, self.variables)
        self.constraints = split_bounds(constraints, self.variables)[2]
        self.strict = [c.strict for c in self.constraints]
        self.tape = Tape([c.expr for c in self.constraints], self.variables)

    def sample(self, count):
        """Boxes a quarter as wide as the root box, at random positions."""
        rng = np.random.default_rng(0)
        width = (self.hi - self.lo) / 4
        lo = rng.uniform(self.lo, self.hi - width, (count, len(width)))
        return lo, np.minimum(lo + width, self.hi)

    def search(self, xp, chunk):
        cert, _, stats = branch_and_bound(
            self.constraints, self.variables, self.lo, self.hi, time.monotonic() + 600, chunk=chunk, xp=xp
        )
        return cert is not None, stats["boxes"]


def best(jobs, rounds):
    """Least wall time of each job in seconds, and its last result."""
    times, results = dict.fromkeys(jobs, float("inf")), {}
    for _ in range(rounds):
        for name, job in jobs.items():
            start = time.perf_counter()
            results[name] = job()
            times[name] = min(times[name], time.perf_counter() - start)
    return times, results


def bound(name, problem, engines, count, args, limit=64):
    lo, hi = problem.sample(count)
    root = problem.hi - problem.lo
    few = min(count, limit)  # the loop has a constant cost per box

    def batched(xp):
        return [
            examine(problem.tape, lo[k : k + 4096], hi[k : k + 4096], problem.strict, root, None, xp)
            for k in range(0, count, 4096)
        ]

    jobs = {"per-box": lambda: examine_per_box(problem.tape, lo[:few], hi[:few], problem.strict, root)}
    jobs.update({str(xp): lambda xp=xp: batched(xp) for xp in engines})
    times, results = best(jobs, args.rounds)
    closed = {str(xp): sum(int(r[0].sum()) for r in results[str(xp)]) for xp in engines}
    assert len(set(closed.values())) == 1, closed
    for engine, seconds in times.items():
        boxes = few if engine == "per-box" else count
        yield ("bound", name, count, engine, f"{boxes / seconds:.0f}")


def search(name, problem, engines, args):
    jobs = {"per-box": lambda: problem.search(engines[0], 1)}
    jobs.update({str(xp): lambda xp=xp: problem.search(xp, 512) for xp in engines})
    times, results = best(jobs, args.search_rounds)
    assert len(set(results.values())) == 1, results
    ((proved, boxes),) = set(results.values())
    for engine, seconds in times.items():
        yield ("search", name + ("" if proved else " (not proved)"), boxes, engine, f"{seconds:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", nargs="+", default=[], metavar=("DIR", "NAME"), help="directory and file stems")
    ap.add_argument("--device", default="cpu", help="torch device")
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 16, 256, 4096, 16384])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--search-rounds", type=int, default=2)
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.setrecursionlimit(20_000)
    np.seterr(all="ignore")
    engines = [get_backend("numpy")]
    try:
        engines.append(get_backend("torch", args.device))
        engines[1].torch.set_num_threads(1)
    except BackendError as e:
        print(f"torch skipped: {e}", file=sys.stderr)
    rows = [("measurement", "problem", "boxes", "engine", "boxes_per_second_or_seconds")]

    def report(lines):
        for row in lines:
            rows.append(row)
            print(*row, sep=",", flush=True)

    if not args.skip_synthetic:
        for name, text in SYNTHETIC.items():
            problem = Problem(text)
            for count in args.counts:
                report(bound(name, problem, engines, count, args))
    for stem in args.queries[1:]:
        problem = Problem((Path(args.queries[0]) / f"{stem}.smt2").read_text())
        report(search(f"query {stem}", problem, engines, args))
    if args.out:
        with open(args.out, "w", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    main()
