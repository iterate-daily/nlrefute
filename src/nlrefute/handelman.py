"""LP certificates: linear infeasibility and the Krivine-Vasilescu-Handelman hierarchy.

With ``g_j = -c_j >= 0`` on the feasible set, look for ``lambda_a >= 0`` with

    sum_a lambda_a * prod_j g_j**a_j  ==  0   (as polynomials)
    sum_{a in S} lambda_a == 1

where S contains the empty product (the constant 1) and the products made only
of strict constraints.  Every product is >= 0 on the feasible set and those in S
are > 0, so such multipliers prove that the set is empty.  Degree 1 with linear
constraints is Farkas' lemma / Motzkin's transposition theorem.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from .exact import solve_support
from .model import Constraint, to_fraction


@dataclass
class ProductCertificate:
    """``sum(multiplier * prod((-c_j)**a_j)) == 0`` with a strictly positive term."""

    constraints: list[Constraint]
    variables: list[sp.Symbol]
    terms: list[tuple[dict[int, int], Fraction]] = field(default_factory=list)

    def verify(self) -> bool:
        """Re-check the certificate from scratch in exact rational arithmetic."""
        gens = self.variables or [sp.Dummy()]
        total = sp.Poly(0, *gens, domain="QQ")
        positive = False
        for exponents, multiplier in self.terms:
            if multiplier < 0 or any(e < 0 for e in exponents.values()):
                return False
            if multiplier == 0:
                continue
            p = sp.Poly(sp.Rational(multiplier.numerator, multiplier.denominator), *gens, domain="QQ")
            for j, e in exponents.items():
                p *= sp.Poly(-self.constraints[j].expr, *gens, domain="QQ") ** e
            total += p
            positive |= all(self.constraints[j].strict for j, e in exponents.items() if e)
        return positive and total.is_zero

    @property
    def degree(self) -> int:
        return max((sum(e.values()) for e, _ in self.terms), default=0)

    def __str__(self):
        lines = ["0 == sum of the following terms, each >= 0 on the feasible set:"]
        for exponents, multiplier in self.terms:
            factors = [
                f"({-self.constraints[j].expr})" + (f"**{e}" if e > 1 else "") for j, e in sorted(exponents.items())
            ]
            lines.append("  " + " * ".join([str(multiplier), *factors]))
        return "\n".join(lines)


def _multiply(p, q):
    out: dict = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            m = tuple(a + b for a, b in zip(m1, m2))
            out[m] = out.get(m, 0) + c1 * c2
    return out


def _generators(polys, box):
    """-c_j in coordinates that map the box to [-1, 1]^n, scaled to max coefficient ~1."""
    n = len(polys[0].gens)
    shift = [(Fraction(0), Fraction(1))] * n
    if box is not None:
        shift = []
        for lo, hi in zip(*box):
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                a, b = Fraction(float(lo)), Fraction(float(hi))
                shift.append((((a + b) / 2).limit_denominator(1000), ((b - a) / 2).limit_denominator(1000) or b - a))
            else:
                shift.append((Fraction(0), Fraction(1)))
    unit = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    zero = (0,) * n
    out, scales = [], []
    for p in polys:
        q: dict = {}
        for mono, coeff in p.terms():
            term = {zero: -to_fraction(coeff)}
            for i, e in enumerate(mono):
                for _ in range(e):
                    term = _multiply(term, {zero: shift[i][0], unit[i]: shift[i][1]})
            for m, c in term.items():
                q[m] = q.get(m, 0) + c
        q = {m: c for m, c in q.items() if c}
        top = max((abs(c) for c in q.values()), default=Fraction(1))
        scale = Fraction(2) ** round(np.log2(float(top))) if top else Fraction(1)
        out.append({m: c / scale for m, c in q.items()})
        scales.append(scale)
    return out, scales


def count_products(degrees, bound, cap):
    """Number of products of total degree <= bound (counting stops above cap)."""
    ways = [1] + [0] * bound
    for d in degrees:
        for t in range(d, bound + 1):
            ways[t] += ways[t - d]
        if sum(ways) > cap:
            return cap + 1
    return sum(ways)


def _products(gens, degrees, bound):
    """All exponent vectors of weighted degree <= bound with their float polynomials."""
    n = len(next(iter(gens[0]))) if gens[0] else 0
    fgens = [{m: float(c) for m, c in g.items()} for g in gens]
    items = [((), {(0,) * n: 1.0}, 0)]
    out = list(items)
    while items:
        new = []
        for exps, poly, deg in items:
            for j in range(exps[-1] if exps else 0, len(gens)):
                if deg + degrees[j] <= bound:
                    new.append(((*exps, j), _multiply(poly, fgens[j]), deg + degrees[j]))
        out += new
        items = new
    return out


def refute_at_degree(constraints, polys, degree, box=None, time_limit=None, max_support=400):
    """One level of the hierarchy.

    Returns ``(certificate, feasible)``; ``certificate`` is None when the LP is
    infeasible or when the exact reconstruction failed.
    """
    live = [j for j, p in enumerate(polys) if not p.is_zero]
    if not live:
        return None, False
    gens, scales = _generators([polys[j] for j in live], box)
    degrees = [max(polys[j].total_degree(), 1) for j in live]
    products = _products(gens, degrees, degree)
    monos = {m: i for i, m in enumerate(sorted({m for _, p, _ in products for m in p}))}
    rows, cols, vals = [], [], []
    norm = np.ones(len(products))
    for k, (_, p, _) in enumerate(products):
        norm[k] = max((abs(c) for c in p.values()), default=0.0) or 1.0
        for m, c in p.items():
            rows.append(monos[m])
            cols.append(k)
            vals.append(c / norm[k])
    strict = [all(constraints[live[j]].strict for j in e) for e, _, _ in products]
    for k, s in enumerate(strict):
        if s:
            rows.append(len(monos))
            cols.append(k)
            vals.append(1.0)
    shape = (len(monos) + 1, len(products))
    options = {} if time_limit is None else {"time_limit": max(float(time_limit), 0.01)}
    lp = linprog(
        np.ones(len(products)),
        A_eq=csc_matrix((vals, (rows, cols)), shape=shape),
        b_eq=np.r_[np.zeros(len(monos)), 1.0],
        bounds=(0, None),
        method="highs-ds",
        options=options,
    )
    if lp.status != 0:
        return None, False
    for tol in (1e-9, 1e-7, 1e-11, 0.0):
        support = [k for k in range(len(products)) if lp.x[k] > tol]
        if not support or len(support) > max_support:
            continue
        exact_products = []
        for k in support:
            p = {(0,) * len(polys[0].gens): Fraction(1)}
            for j in products[k][0]:
                p = _multiply(p, gens[j])
            exact_products.append(p)
        used = sorted({m for p in exact_products for m in p})
        table = [[p.get(m, Fraction(0)) for p in exact_products] for m in used]
        table.append([Fraction(int(strict[k])) for k in support])
        guess = [Fraction(float(lp.x[k] / norm[k])).limit_denominator(10**9) for k in support]
        x = solve_support(table, [Fraction(0)] * len(used) + [Fraction(1)], guess)
        if x is None or min(x) < 0:
            continue
        terms = []
        for k, value in zip(support, x):
            if value == 0:
                continue
            exponents: dict[int, int] = {}
            for j in products[k][0]:
                exponents[live[j]] = exponents.get(live[j], 0) + 1
                value /= scales[j]
            terms.append((exponents, value))
        cert = ProductCertificate(list(constraints), list(polys[0].gens), terms)
        if cert.verify():
            return cert, True
    return None, True


def hierarchy(constraints, polys, max_degree, box=None, deadline=None, max_products=6000):
    """Climb the hierarchy.  Returns ``(certificate, numeric_degree, log)``."""
    log = []
    numeric = None
    degrees = [max(p.total_degree(), 1) for p in polys if not p.is_zero]
    start = max(degrees, default=1)
    for d in range(start, max(max_degree, start) + 1):
        left = None if deadline is None else deadline - time.monotonic()
        if left is not None and left <= 0:
            break
        size = count_products(degrees, d, max_products)
        if size > max_products:
            log.append({"degree": d, "skipped": f"more than {max_products} products"})
            break
        t0 = time.monotonic()
        cert, feasible = refute_at_degree(constraints, polys, d, box, left)
        log.append({"degree": d, "products": size, "feasible": feasible, "seconds": round(time.monotonic() - t0, 4)})
        if cert is not None:
            return cert, d, log
        if feasible and numeric is None:
            numeric = d
    return None, numeric, log
