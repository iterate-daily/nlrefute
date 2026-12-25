"""Dispatcher: the counterpart of main.m and classification.m."""

from __future__ import annotations

import sys
import time

import numpy as np
import sympy as sp

from . import handelman
from .alphabb import branch_and_bound
from .backend import get_backend
from .bounds import derive_box, split_bounds
from .classify import Kind, as_poly, classify, variables_of
from .model import Constraint, Formula, Result, to_formula
from .parser import parse
from .quadratic import refute_convex
from .witness import Checker, Search, linear_witness

METHODS = ("auto", "linear", "convex", "handelman", "alphabb")
_SEARCH_RADIUS = 2.0  # half width of the search box for unbounded variables, as in MATLAB


def refute(
    constraints,
    bounds=None,
    *,
    method="auto",
    timeout=60.0,
    max_degree=None,
    max_products=6000,
    max_boxes=2_000_000,
    atan2_order="yx",
    seed=0,
    backend="numpy",
    device=None,
    batch_size=512,
) -> Result:
    """Try to show that a conjunction of real constraints has no solution.

    ``constraints`` is a string (infix or SMT-LIB) or an iterable of strings,
    SymPy expressions (``e`` means ``e <= 0``), SymPy relationals or
    :class:`Constraint`.  ``bounds`` maps variables (or names) to ``(lo, hi)``;
    either side may be None.  See :class:`Result` for what is returned.

    ``backend`` (``"numpy"`` or ``"torch"``) and ``device`` choose where the
    alpha-BB search bounds its boxes, ``batch_size`` boxes at a time.  A finished
    tree is always re-proved on NumPy, so ``certified`` means the same everywhere.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    xp = get_backend(backend, device)
    t0 = time.monotonic()
    deadline = t0 + timeout
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 20_000))  # 2018 queries nest a few hundred levels
    options = dict(method=method, max_degree=max_degree, max_products=max_products, max_boxes=max_boxes, seed=seed)
    options.update(xp=xp, batch_size=batch_size)
    results = []
    try:
        with np.errstate(all="ignore"):
            for branch in _collect(constraints, bounds, atan2_order).branches():
                r = _conjunction(branch, deadline, **options)
                results.append(r)
                if r.status == "sat" and r.certified:
                    break
    finally:
        sys.setrecursionlimit(limit)
    out = _combine(results)
    out.stats["seconds"] = round(time.monotonic() - t0, 4)
    return out


def _collect(constraints, bounds, order) -> Formula:
    items = [constraints] if isinstance(constraints, (str, Formula, Constraint, sp.Basic)) else list(constraints)
    parts: list[Formula] = []
    for item in items:
        parts += parse(item, order) if isinstance(item, str) else [to_formula(item)]
    known = {}
    for part in parts:
        for branch in _atoms(part):
            known.update({s.name: s for s in branch.expr.free_symbols})
    for key, (lo, hi) in (bounds or {}).items():
        v = key if isinstance(key, sp.Symbol) else known.get(key, sp.Symbol(str(key), real=True))
        if lo is not None and lo != -np.inf:
            parts.append(Formula.atom(sp.sympify(lo) - v))
        if hi is not None and hi != np.inf:
            parts.append(Formula.atom(v - sp.sympify(hi)))
    return Formula("and", tuple(parts))


def _atoms(f: Formula):
    if f.op == "atom":
        yield f.args[0]
    else:
        for a in f.args:
            yield from _atoms(a)


def _combine(results) -> Result:
    if not results:
        return Result("unsat", "trivial", True, reason="the formula is false")
    if len(results) == 1:
        return results[0]
    sat = sorted((r for r in results if r.status == "sat"), key=lambda r: not r.certified)
    methods = "+".join(dict.fromkeys(r.method for r in results if r.method))
    stats = {"branches": len(results)}
    if sat:
        best = sat[0]
        return Result("sat", best.method, best.certified, None, best.witness, best.reason, stats, results)
    if all(r.status == "unsat" for r in results):
        certificates = [r.certificate for r in results]
        return Result("unsat", methods, all(r.certified for r in results), certificates, stats=stats, branches=results)
    reason = "; ".join(dict.fromkeys(r.reason for r in results if r.status == "unknown" and r.reason))
    return Result("unknown", methods, reason=reason, stats=stats, branches=results)


def _constant_truth(c: Constraint):
    """Truth value of a variable-free constraint, or None when undecided."""
    return c.expr.is_negative if c.strict else c.expr.is_nonpositive


def _conjunction(constraints, deadline, method, **options) -> Result:
    live = []
    for c in constraints:
        if c.expr.free_symbols:
            live.append(c)
            continue
        truth = _constant_truth(c)
        if truth is None:
            return Result("unknown", "trivial", reason=f"cannot decide the constant constraint {c}")
        if not truth:
            return Result("unsat", "trivial", True, reason=f"{c} is false")
    if not live:
        return Result("sat", "trivial", True, witness={}, reason="no constraints on variables")
    constraints = list(dict.fromkeys(live))
    variables = variables_of(constraints)
    if any(not v.is_extended_real for v in variables):
        # Plain sympy.Symbol("x") is complex; everything here is over the reals.
        rename = {v: sp.Symbol(v.name, real=True) for v in variables}
        constraints = [Constraint(c.expr.xreplace(rename), c.strict) for c in constraints]
        variables = [rename[v] for v in variables]
    return _Conjunction(constraints, variables, deadline, **options).solve(method)


class _Conjunction:
    def __init__(self, constraints, variables, deadline, max_degree, max_products, max_boxes, seed, xp, batch_size):
        self.constraints = constraints
        self.variables = variables
        self.deadline = deadline
        self.max_degree = max_degree
        self.max_products = max_products
        self.max_boxes = max_boxes
        self.xp, self.batch_size = xp, batch_size
        self.kinds = [classify(c.expr) for c in constraints]
        self.polys = [as_poly(c.expr, variables) for c in constraints]
        self.stats = {"kinds": {k.value: self.kinds.count(k) for k in Kind if k in self.kinds}}
        self.search = Search(constraints, variables, seed)
        self.box = derive_box(constraints, variables)
        self.bounded = bool(np.isfinite(self.box[0]).all() and np.isfinite(self.box[1]).all())

    def solve(self, method) -> Result:
        steps = {
            "auto": (self.linear, self.convex, self.sample, self.handelman, self.alphabb),
            "linear": (self.linear,),
            "convex": (self.convex,),
            "handelman": (self.handelman,),
            "alphabb": (self.sample, self.alphabb),
        }[method]
        reasons = []
        for step in steps:
            r = step()
            if isinstance(r, Result):
                r.stats = {**self.stats, **r.stats}
                return r
            if r:
                reasons.append(r)
        if self.search.best is not None:
            reason = "zero lies inside the rounding error of a constraint at the witness"
            return self._sat(self.search.best, "search", False, reason)
        return Result("unknown", "", reason="; ".join(reasons), stats=self.stats)

    def _sat(self, point, method, certified=True, reason=""):
        witness = {v: sp.Rational(q.numerator, q.denominator) for v, q in zip(self.variables, point)}
        return Result("sat", method, certified, witness=witness, reason=reason, stats=self.stats)

    def linear(self):
        """LP on the linear constraints; decides the problem if all are linear."""
        rows = [i for i, k in enumerate(self.kinds) if k is Kind.LINEAR]
        if not rows:
            return "no linear constraints"
        cs, ps = [self.constraints[i] for i in rows], [self.polys[i] for i in rows]
        cert, _ = handelman.refute_at_degree(cs, ps, 1, self._scaling_box())
        if cert is not None:
            return Result("unsat", "linear", True, cert)
        if len(rows) == len(self.constraints):
            point = linear_witness(cs, ps, Checker(cs, self.variables))
            if point is not None:
                return self._sat(point, "linear")
        return "the linear constraints alone are not refuted"

    def convex(self):
        if any(k not in (Kind.LINEAR, Kind.CONVEX) for k in self.kinds):
            return ""
        if Kind.CONVEX not in self.kinds:
            return ""
        cert = refute_convex(self.constraints, self.variables)
        if cert is not None:
            return Result("unsat", "convex", True, cert)
        return "no convex quadratic certificate"

    def _scaling_box(self):
        lo, hi = self.box
        return (lo, hi) if np.all(lo <= hi) else None

    def _search_box(self):
        """The derived box, with invented bounds for unbounded variables."""
        lo, hi = self.box[0].copy(), self.box[1].copy()
        r = _SEARCH_RADIUS
        for i in range(len(lo)):
            if not np.isfinite(lo[i]) and not np.isfinite(hi[i]):
                lo[i], hi[i] = -r, r
            elif not np.isfinite(lo[i]):
                lo[i] = hi[i] - 2 * r
            elif not np.isfinite(hi[i]):
                hi[i] = lo[i] + 2 * r
        return lo, hi

    def sample(self):
        lo, hi = self._search_box()
        for scale in (1.0,) if self.bounded else (1.0, 10.0, 1000.0):
            grow = (hi - lo) * (scale - 1) / 2
            a = np.where(np.isfinite(self.box[0]), lo, lo - grow)
            b = np.where(np.isfinite(self.box[1]), hi, hi + grow)
            q = self.search.run(a, b, self.deadline)
            if q is not None:
                return self._sat(q, "search")
        return None

    def handelman(self):
        if any(p is None for p in self.polys):
            return "Handelman needs polynomial constraints" if len(self.polys) else ""
        top = max(p.total_degree() for p in self.polys)
        limit = self.max_degree if self.max_degree is not None else max(top + 2, 4)
        cert, numeric, log = handelman.hierarchy(
            self.constraints, self.polys, limit, self._scaling_box(), self.deadline, self.max_products
        )
        self.stats["handelman"] = log
        if cert is not None:
            return Result("unsat", "handelman", True, cert)
        if numeric is not None:
            # LP tolerances alone are not evidence: report nothing stronger than unknown.
            return f"the degree {numeric} Handelman LP is feasible numerically but has no exact certificate"
        return f"no Handelman certificate up to degree {log[-1]['degree'] if log else 0}"

    def alphabb(self):
        lo, hi = self.box
        if np.any(lo > hi):
            return "the bounds are contradictory"
        _, _, others = split_bounds(self.constraints, self.variables)
        if not others:
            return "only bound constraints"
        # Re-checking the finished tree costs about as much as building it.
        now = time.monotonic()
        search_until = now + 0.6 * (self.deadline - now)
        cert, witness, stats = branch_and_bound(
            others,
            self.variables,
            lo,
            hi,
            search_until,
            self.max_boxes,
            chunk=self.batch_size,
            on_point=self.search.try_point,
            xp=self.xp,
        )
        self.stats["alphabb"] = stats
        if witness is not None:
            return self._sat(witness, "alphabb")
        if cert is None:
            if stats["stopped"] == "unbounded":
                names = [str(v) for v, a, b in zip(self.variables, lo, hi) if not np.isfinite(a + b)]
                return "alpha-BB needs finite bounds for " + ", ".join(names)
            return f"alpha-BB stopped: {stats['stopped']} after {stats['boxes']} boxes"
        cert.constraints = list(self.constraints)
        return self._check_tree(cert, others, stats)

    def _check_tree(self, cert, others, stats):
        # The tree was built on the non-bound constraints; give bounds weight 0.
        where = [self.constraints.index(c) for c in others]
        m = len(self.constraints)
        for k, (p, w) in enumerate(zip(cert.points, cert.weights)):
            full_p = np.repeat(p[:, :1], m, axis=1)
            full_w = np.zeros((len(w), m))
            full_p[:, where], full_w[:, where] = p, w
            cert.points[k], cert.weights[k] = full_p, full_w
        stats["leaves"] = cert.leaves
        if cert.verify(self.deadline):
            return Result("unsat", "alphabb", True, cert)
        return Result(
            "unsat", "alphabb", False, cert, reason="the rigorous re-check of the tree failed or ran out of time"
        )
