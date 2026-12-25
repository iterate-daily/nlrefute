"""Small exact linear algebra helpers over the rationals."""

from __future__ import annotations

from fractions import Fraction

from sympy import QQ
from sympy.polys.matrices import DomainMatrix


def solve_support(rows, rhs, guess):
    """Solve ``rows * x = rhs`` exactly; free unknowns are taken from ``guess``.

    Returns a list of Fractions, or None when the system is inconsistent.
    """
    n = len(guess)
    data = [[QQ(v.numerator, v.denominator) for v in (*r, b)] for r, b in zip(rows, rhs)]
    if not data:
        return [Fraction(g) for g in guess]
    reduced, pivots = DomainMatrix(data, (len(data), n + 1), QQ).to_sparse().rref()
    if n in pivots:
        return None
    r = reduced.to_dense().to_list()
    x = [Fraction(g) for g in guess]
    free = [j for j in range(n) if j not in set(pivots)]
    for i, p in enumerate(pivots):
        row = r[i]
        value = Fraction(int(row[n].numerator), int(row[n].denominator))
        for j in free:
            if row[j]:
                value -= Fraction(int(row[j].numerator), int(row[j].denominator)) * x[j]
        x[p] = value
    return x


def complete_square(q, b, c):
    """Exact minimum of x'Qx + b'x + c over R^n; None when unbounded below."""
    n = len(b)
    q = [list(r) for r in q]
    b = list(b)
    left = set(range(n))
    while left:
        if any(q[i][i] < 0 for i in left):
            return None
        pivot = next((i for i in sorted(left) if q[i][i] > 0), None)
        if pivot is None:
            if any(q[i][j] != 0 for i in left for j in left) or any(b[i] != 0 for i in left):
                return None
            return c
        left.remove(pivot)
        d = q[pivot][pivot]
        c -= b[pivot] ** 2 / (4 * d)
        for i in left:
            b[i] -= q[i][pivot] * b[pivot] / d
        for i in left:
            for j in left:
                q[i][j] -= q[i][pivot] * q[pivot][j] / d
    return c
