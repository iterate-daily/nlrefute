"""Search for a feasible point and check it."""

from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.optimize import linprog, minimize

from . import interval as iv
from .bounds import split_bounds
from .classify import as_poly
from .exact import solve_support
from .jets import Tape
from .model import to_fraction


class Checker:
    """Decides whether a rational point satisfies all constraints."""

    def __init__(self, constraints, variables):
        self.constraints = constraints
        self.variables = variables
        polys = [as_poly(c.expr, variables) for c in constraints]
        self.exact = [(p, c) for p, c in zip(polys, constraints) if p is not None]
        self.other = [c for p, c in zip(polys, constraints) if p is None]
        self.tape = Tape([c.expr for c in self.other], variables) if self.other else None

    def check(self, point) -> str | None:
        """``"certified"``, ``"numeric"`` (undecided within rounding) or None."""
        point = [Fraction(v) for v in point]
        values = [sp.Rational(v.numerator, v.denominator) for v in point]
        for p, c in self.exact:
            v = p.eval(tuple(values)) if len(values) > 1 else p.eval(values[0])
            if v > 0 or (c.strict and v == 0):
                return None
        if self.tape is None:
            return "certified"
        lo = np.array([[iv.fraction_down(v) for v in point]])
        hi = np.array([[iv.fraction_up(v) for v in point]])
        verdict = "certified"
        for c, (v, _, _, undefined) in zip(self.other, self.tape.eval(lo, hi, 0, True)):
            a, b = float(v[0][0]), float(v[1][0])
            if undefined[0] or not np.isfinite(a) or not np.isfinite(b):
                return None
            if b < 0 or (b == 0 and not c.strict):
                continue
            if a > 0 or (c.strict and a == 0 == b):
                return None
            # Zero lies in the enclosure: see whether SymPy can settle it.
            s = c.expr.subs(dict(zip(self.variables, values)))
            decided = s.is_negative if c.strict else s.is_nonpositive
            if decided is False:
                return None
            if decided is None:
                verdict = "numeric"
        return verdict


def _candidates(x, box):
    yield [Fraction(float(v)) for v in x]
    for digits in (1, 10, 1000, 10**6):
        snapped = [Fraction(float(v)).limit_denominator(digits) for v in x]
        yield snapped
    if box is not None:
        lo, hi = box
        yield [
            a
            if a is not None and abs(float(a) - v) <= 1e-7 * (1 + abs(v))
            else b
            if b is not None and abs(float(b) - v) <= 1e-7 * (1 + abs(v))
            else Fraction(float(v))
            for a, b, v in zip(lo, hi, x)
        ]


class Search:
    """Multi-start local minimisation of the largest constraint value."""

    def __init__(self, constraints, variables, seed=0):
        self.constraints = constraints
        self.variables = variables
        self.checker = Checker(constraints, variables)
        lo, hi, self.others = split_bounds(constraints, variables)
        self.exact_box = lo, hi
        self.rng = np.random.default_rng(seed)
        self.f = sp.lambdify(variables, [c.expr for c in self.others], "numpy", cse=True)
        self.best = None  # numeric witness, kept in case nothing better turns up

    def values(self, x):
        """Constraint values at the rows of x, shape (m, N)."""
        x = np.atleast_2d(x)
        with np.errstate(all="ignore"):
            out = [np.broadcast_to(np.real(v), x.shape[:1]) for v in self.f(*x.T)]
        return np.nan_to_num(np.array(out, dtype=float), nan=1e300, posinf=1e300, neginf=-1e300)

    def try_point(self, x):
        for q in _candidates(x, self.exact_box):
            verdict = self.checker.check(q)
            if verdict == "certified":
                return q
            if verdict == "numeric" and self.best is None:
                self.best = q
        return None

    def run(self, lo, hi, deadline, samples=512, starts=6):
        """Return a certified witness inside the finite box, or None."""
        n = len(lo)
        if np.any(lo > hi):
            return None
        points = [np.clip(0.0, lo, hi) * np.ones(n), (lo + hi) / 2, lo, hi]
        points = np.vstack([np.array(points), self.rng.uniform(lo, hi, (samples, n))])
        if not self.others:
            return next((q for p in points[:4] if (q := self.try_point(p)) is not None), None)
        worst = self.values(points).max(axis=0)
        order = np.argsort(worst, kind="stable")
        for k in order[:3]:
            if worst[k] <= 1e-9 and (q := self.try_point(points[k])) is not None:
                return q
        width = np.where(hi > lo, hi - lo, 1.0)
        for k in order[:starts]:
            if time.monotonic() > deadline:
                break
            x = self._local(points[k], lo, width, hi > lo)
            if x is None:
                continue
            x = np.clip(x, lo, hi)
            if self.values(x).max() <= 1e-7 and (q := self.try_point(x)) is not None:
                return q
        return None

    def _local(self, x0, lo, width, free):
        """min t subject to c_j(x) <= t, in coordinates scaled to the unit box."""

        def cons(z):
            return z[-1] - self.values(lo + z[:-1] * width)[:, 0]

        n = len(lo)

        def jac(z):
            h = 1e-7
            steps = np.where(z[:-1] + h > 1, -h, h)
            x = lo + (z[:-1] + np.vstack([np.zeros(n), np.diag(steps)])) * width
            v = self.values(x)
            return np.c_[-(v[:, 1:] - v[:, :1]) / steps, np.ones(len(v))]

        z0 = np.r_[(x0 - lo) / width, 0.0]
        z0[-1] = self.values(x0).max()
        if z0[-1] >= 1e299:
            return None
        try:
            r = minimize(
                lambda z: z[-1],
                z0,
                jac=lambda z: np.r_[np.zeros(n), 1.0],
                bounds=[(0, 1 if f else 0) for f in free] + [(None, None)],
                constraints={"type": "ineq", "fun": cons, "jac": jac},
                method="SLSQP",
                options={"maxiter": 60, "ftol": 1e-12},
            )
        except (ValueError, OverflowError):
            return None
        return lo + r.x[:-1] * width if np.isfinite(r.x).all() else None


def linear_witness(constraints, polys, checker):
    """A feasible point of a linear system, exactly on its active constraints if needed."""
    n = len(polys[0].gens)
    unit = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    a = [[to_fraction(p.coeff_monomial(u)) for u in unit] for p in polys]
    b = [-to_fraction(p.coeff_monomial((0,) * n)) for p in polys]
    fa, fb = np.array(a, dtype=float), np.array(b, dtype=float)
    scale = np.maximum(np.abs(fa).max(axis=1), 1e-300)
    fa, fb = fa / scale[:, None], fb / scale
    # Maximise the margin t (at most 1) to get an interior point when there is one.
    lp = linprog(
        np.r_[np.zeros(n), -1.0],
        A_ub=np.c_[fa, np.ones(len(fb))],
        b_ub=fb,
        bounds=[(None, None)] * n + [(None, 1.0)],
        method="highs-ds",
    )
    if lp.status != 0:
        return None
    x = lp.x[:n]
    guess = [Fraction(float(v)) for v in x]
    if checker.check(guess) == "certified":
        return guess
    active = np.abs(fa @ x - fb) <= 1e-7 * (1 + np.abs(fb))
    rows = [a[j] for j in range(len(b)) if active[j]]
    point = solve_support(rows, [b[j] for j in range(len(b)) if active[j]], guess)
    if point is not None and checker.check(point) == "certified":
        return point
    return None
