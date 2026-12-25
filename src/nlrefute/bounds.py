"""Rigorous variable bounds implied by the constraints."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

from . import interval as iv
from .classify import as_poly
from .jets import Tape
from .model import to_fraction


def split_bounds(constraints, variables):
    """Separate single-variable linear constraints from the rest.

    Returns ``(lo, hi, others)`` with exact Fractions (None when absent).
    """
    n = len(variables)
    index = {v: i for i, v in enumerate(variables)}
    lo: list[Fraction | None] = [None] * n
    hi: list[Fraction | None] = [None] * n
    others = []
    for c in constraints:
        free = c.expr.free_symbols
        p = as_poly(c.expr, list(free)) if len(free) == 1 else None
        if p is None or p.total_degree() != 1:
            others.append(c)
            continue
        i = index[p.gens[0]]
        a, b = (to_fraction(q) for q in p.all_coeffs())
        root = -b / a
        if a > 0:
            hi[i] = root if hi[i] is None else min(hi[i], root)
        else:
            lo[i] = root if lo[i] is None else max(lo[i], root)
    return lo, hi, others


def _root_up(value, k):
    """Upper bound of value**(1/k) for value >= 0."""
    r = value ** (1.0 / k)
    return r if r in (0.0, np.inf) else r * (1 + 1e-12)


def derive_box(constraints, variables, passes=6):
    """Floating-point box containing every solution (entries may be infinite).

    Starts from the explicit bounds, then isolates each term ``a*x_i**k`` of each
    constraint and bounds the remaining terms by interval arithmetic.
    """
    lo_q, hi_q, others = split_bounds(constraints, variables)
    lo = np.array([-np.inf if q is None else iv.fraction_down(q) for q in lo_q])
    hi = np.array([np.inf if q is None else iv.fraction_up(q) for q in hi_q])
    if np.all(np.isfinite(lo) & np.isfinite(hi)) or np.any(lo > hi):
        return lo, hi
    index = {v: i for i, v in enumerate(variables)}
    work = []
    for c in others:
        terms = sp.Add.make_args(sp.expand(c.expr))
        isolated = []
        for t, term in enumerate(terms):
            coeff, rest = term.as_coeff_Mul()
            base, k = rest.as_base_exp()
            if base in index and k.is_Integer and k > 0 and coeff.is_Rational:
                isolated.append((t, to_fraction(coeff), index[base], int(k)))
        if isolated:
            work.append((Tape(terms, variables), isolated))
    for _ in range(passes):
        old = lo.copy(), hi.copy()
        for tape, isolated in work:
            for t, a, i, k in isolated:
                values = tape.eval(lo[None], hi[None], order=0, rigorous=True)
                rest = (np.zeros(1), np.zeros(1))
                for s, value in enumerate(values):
                    if s != t:
                        rest = iv.add(rest, value[0])
                # a * x**k <= -rest <= top
                top = -float(rest[0][0])
                if not np.isfinite(top):
                    continue
                inv = Fraction(1) / a
                q = Fraction(top) * inv
                new_lo, new_hi = -np.inf, np.inf
                if a > 0:
                    r = iv.fraction_up(q)
                    if k % 2 == 0:
                        if r < 0:
                            continue
                        new_hi = _root_up(r, k)
                        new_lo = -new_hi
                    else:
                        new_hi = _root_up(r, k) if r >= 0 else -(((-r) ** (1.0 / k)) * (1 - 1e-12))
                elif k % 2 == 1:
                    r = iv.fraction_down(q)
                    new_lo = -_root_up(-r, k) if r <= 0 else (r ** (1.0 / k)) * (1 - 1e-12)
                if max(lo[i], new_lo) <= min(hi[i], new_hi):
                    lo[i], hi[i] = max(lo[i], new_lo), min(hi[i], new_hi)
        if np.array_equal(old[0], lo) and np.array_equal(old[1], hi):
            break
    return lo, hi
