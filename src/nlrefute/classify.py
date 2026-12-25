"""Classification of constraints (port of classification.m / isConvex.m / isPolynomial.m)."""

from __future__ import annotations

from enum import Enum

import sympy as sp

from .exact import complete_square


class Kind(str, Enum):
    LINEAR = "linear"
    CONVEX = "convex"  # convex quadratic
    POLYNOMIAL = "polynomial"
    GENERAL = "general"


def variables_of(constraints) -> list[sp.Symbol]:
    """Free variables, x2 before x10."""

    def key(s):
        head = s.name.rstrip("0123456789")
        tail = s.name[len(head) :]
        return head, int(tail or -1), s.name

    return sorted(set().union(*(c.expr.free_symbols for c in constraints)), key=key)


def as_poly(expr, variables):
    """``expr`` as a Poly with rational coefficients, or None."""
    if not variables:
        return None
    try:
        p = sp.Poly(expr, *variables)
    except sp.PolynomialError:
        return None
    if any(not c.is_Rational for c in p.coeffs()):
        return None
    return sp.Poly(p.as_expr(), *variables, domain="QQ")


def quadratic_form(poly):
    """(Q, b, c) with poly = x'Qx + b'x + c, all rational."""
    n = len(poly.gens)
    q = [[sp.S(0)] * n for _ in range(n)]
    b = [sp.S(0)] * n
    c = sp.S(0)
    for mono, coeff in poly.terms():
        idx = [i for i, e in enumerate(mono) for _ in range(e)]
        if len(idx) == 2:
            q[idx[0]][idx[1]] += coeff / 2
            q[idx[1]][idx[0]] += coeff / 2
        elif len(idx) == 1:
            b[idx[0]] += coeff
        else:
            c += coeff
    return q, b, c


def classify(expr, variables=None) -> Kind:
    if variables is None:
        variables = sorted(expr.free_symbols, key=str)
    if not variables:
        return Kind.LINEAR
    p = as_poly(expr, variables)
    if p is None:
        return Kind.GENERAL
    if p.total_degree() <= 1:
        return Kind.LINEAR
    if p.total_degree() == 2:
        q, _, _ = quadratic_form(p)
        if complete_square(q, [sp.S(0)] * len(q), sp.S(0)) is not None:
            return Kind.CONVEX
    return Kind.POLYNOMIAL
