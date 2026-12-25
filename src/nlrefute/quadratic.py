"""Convex quadratic systems (the "direct convex optimisation" branch of classification.m)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.optimize import minimize, nnls

from .classify import as_poly, quadratic_form
from .exact import complete_square
from .model import Constraint


@dataclass
class QuadraticCertificate:
    """Multipliers mu >= 0 such that min over R^n of sum(mu_j * c_j) is positive."""

    constraints: list[Constraint]
    variables: list[sp.Symbol]
    multipliers: list[Fraction]

    def minimum(self):
        """Exact minimum of the aggregated quadratic, or None if unbounded."""
        total = sum(
            (sp.Rational(m.numerator, m.denominator) * c.expr for m, c in zip(self.multipliers, self.constraints)),
            sp.S(0),
        )
        p = as_poly(sp.expand(total), self.variables)
        if p is None or p.total_degree() > 2:
            return None
        return complete_square(*quadratic_form(p))

    def verify(self) -> bool:
        if any(m < 0 for m in self.multipliers) or not any(self.multipliers):
            return False
        low = self.minimum()
        if low is None:
            return False
        strict = any(c.strict for m, c in zip(self.multipliers, self.constraints) if m > 0)
        return bool(low > 0 or (strict and low >= 0))

    def __str__(self):
        parts = [f"  {m} * ({c.expr})" for m, c in zip(self.multipliers, self.constraints) if m]
        return f"minimum over R^n is {self.minimum()} for the sum of\n" + "\n".join(parts)


def refute_convex(constraints, variables):
    """Try to certify infeasibility of convex quadratic constraints on R^n."""
    n = len(variables)
    f = sp.lambdify(variables, [c.expr for c in constraints], "math")
    jac = sp.lambdify(variables, [[sp.diff(c.expr, v) for v in variables] for c in constraints], "math")
    m = len(constraints)
    try:
        start = np.zeros(n)
        r = minimize(
            lambda z: z[-1],
            np.r_[start, max(f(*start))],
            jac=lambda z: np.r_[np.zeros(n), 1.0],
            constraints={
                "type": "ineq",
                "fun": lambda z: z[-1] - np.array(f(*z[:-1]), dtype=float),
                "jac": lambda z: np.c_[-np.array(jac(*z[:-1]), dtype=float), np.ones(m)],
            },
            method="SLSQP",
            options={"maxiter": 200, "ftol": 1e-12},
        )
        values = np.array(f(*r.x[:-1]), dtype=float)
        gradient = np.array(jac(*r.x[:-1]), dtype=float)
    except (OverflowError, ValueError):
        return None
    if not np.isfinite(values).all() or values.max() < -1e-9:
        return None
    active = values >= values.max() - 1e-6 * (1 + abs(values.max()))
    a = np.vstack([gradient.T, np.ones(m)])[:, active]
    try:
        mu, _ = nnls(a, np.r_[np.zeros(n), 1.0])
    except RuntimeError:
        return None
    full = np.zeros(m)
    full[active] = mu
    for digits in (1, 100, 10**6, 10**12):
        cert = QuadraticCertificate(
            list(constraints),
            list(variables),
            [Fraction(float(v)).limit_denominator(digits) for v in full],
        )
        if cert.verify():
            return cert
    return None
